#include "llm_sim/engine.hpp"
#include "llm_sim/scheduler.hpp"
#include "llm_sim/request.hpp"
#include "llm_sim/kv_cache.hpp"

#include <algorithm>
#include <chrono>
#include <deque>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace llm_sim {
namespace {

constexpr Time prefill_launch_us = 250;
constexpr Time prefill_token_us = 4;
constexpr Time decode_launch_us = 750;
constexpr Time decode_sequence_us = 90;
constexpr TokenCount attention_tokens_per_us = 32;
constexpr TokenCount max_request_tokens = 1'000'000;
constexpr Time max_arrival_us = 1'000'000'000'000;

// Ranking uses the median of completed requests in each input-length bucket.
// KV reservation keeps the original, independent global P90 estimator.
class LengthHistory {
    struct Bucket {
        std::deque<TokenCount> samples;
        TokenCount median = 32;
    };
    std::array<Bucket, 4> buckets_;
    static std::size_t group(TokenCount input) {
        if (input <= 64) return 0;
        if (input <= 256) return 1;
        if (input <= 512) return 2;
        return 3;
    }
public:
    void observe(TokenCount input, TokenCount length) {
        auto& bucket = buckets_[group(input)];
        if (bucket.samples.size() == 128) bucket.samples.pop_front();
        bucket.samples.push_back(length);
        std::vector<TokenCount> values(bucket.samples.begin(), bucket.samples.end());
        const auto middle = values.begin() + static_cast<std::ptrdiff_t>((values.size() - 1) / 2);
        std::nth_element(values.begin(), middle, values.end());
        bucket.median = *middle;
    }
    TokenCount predict(const Request& request) const {
        return std::min(request.max_output_tokens, buckets_[group(request.input_tokens)].median);
    }
};

struct RoundLimits {
    std::size_t admission_limit;
    TokenCount budget;
    TokenCount chunk;
};

RoundLimits round_limits(const Limits& limits, const Scheduling& scheduling,
                         std::size_t batch_limit, std::size_t decoding, std::size_t waiting,
                         Time previous_decode, Time previous_prefill) {
    RoundLimits round{batch_limit, limits.step_tokens - static_cast<TokenCount>(decoding),
                      limits.prefill_chunk_tokens};
    // Only restrict new admissions. Running sequences retain their slots.
    if (scheduling.adaptive_batch && previous_decode > scheduling.target_gap_us * 3 / 4) {
        round.admission_limit = std::max<std::size_t>(1, batch_limit * 2 / 3);
    }
    if (scheduling.adaptive_prefill && decoding > 0) {
        const auto headroom = scheduling.target_gap_us - std::min(scheduling.target_gap_us, previous_decode);
        const TokenCount allowance = previous_prefill > headroom ? 64 : (waiting > 4 ? 256 : 128);
        round.budget = std::min(round.budget, allowance);
        round.chunk = round.chunk == 0 ? allowance : std::min(round.chunk, allowance);
    } else if (scheduling.adaptive_prefill && round.chunk == 0) {
        round.chunk = limits.step_tokens;
    }
    return round;
}

TokenCount reservation(const Request& request) {
    // The final output is returned without feeding it back into the model.
    return request.input_tokens + request.output_tokens - 1;
}

double nearest_rank_ms(std::vector<Time>& samples, std::size_t percentile) {
    std::sort(samples.begin(), samples.end());
    const auto rank = (samples.size() / 100) * percentile
        + ((samples.size() % 100) * percentile + 99) / 100;
    return static_cast<double>(samples[rank - 1]) / 1000.0;
}

TokenCount predict_length(const Request& request, const Scheduling& scheduling,
                          const std::deque<TokenCount>& history) {
    if (scheduling.kv == KvPolicy::oracle && !scheduling.model_stop) return request.output_tokens;
    if (scheduling.kv == KvPolicy::dynamic) return 1;
    if (scheduling.kv != KvPolicy::predicted) return request.max_output_tokens;
    if (history.empty()) return std::min<TokenCount>(32, request.max_output_tokens);
    std::vector<TokenCount> sorted(history.begin(), history.end());
    const auto rank = (sorted.size() * 9 + 9) / 10 - 1;
    std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(rank), sorted.end());
    return std::min(sorted[rank], request.max_output_tokens);
}

void summarize(Run& result, const std::vector<Request>& requests, std::vector<Time>& gaps,
               double idle_area, double paused_area);

}  // namespace

StepTiming SimulatedBackend::execute(const Batch& batch) {
    StepTiming timing;
    if (!batch.decode.empty()) {
        timing.decode_us = decode_launch_us;
        for (const auto& item : batch.decode) {
            timing.decode_us += decode_sequence_us + item.context_tokens / attention_tokens_per_us;
        }
    }
    if (!batch.prefill.empty()) {
        timing.prefill_us = prefill_launch_us;
        for (const auto& item : batch.prefill) {
            timing.prefill_us += prefill_token_us * item.input_tokens;
        }
    }
    return timing;
}

Engine::Engine(Limits limits, ExecutionBackend& backend, Scheduling scheduling)
    : limits_(limits), backend_(backend), scheduling_(scheduling) {
    if (limits_.kv_tokens <= 0 || limits_.batch_size <= 0 || limits_.step_tokens <= 0) {
        throw std::invalid_argument("KV capacity, batch size and step token budget must be positive");
    }
    if (limits_.prefill_chunk_tokens < 0) {
        throw std::invalid_argument("prefill chunk size must be non-negative");
    }
    if (scheduling_.target_gap_us <= 0 || scheduling_.target_gap_us > max_arrival_us) {
        throw std::invalid_argument("target gap must be in [1, 10^12] microseconds");
    }
}

std::size_t Engine::submit(Request request) {
    if (request.arrival_us < 0 || request.arrival_us > max_arrival_us ||
        request.input_tokens <= 0 || request.input_tokens > max_request_tokens ||
        request.output_tokens <= 0 || request.output_tokens > max_request_tokens) {
        throw std::invalid_argument("arrival_us must be in [0, 10^12] and token counts in [1, 10^6]");
    }
    const auto max_output = request.max_output_tokens ? request.max_output_tokens : request.output_tokens;
    if (max_output < request.output_tokens || max_output > max_request_tokens) {
        throw std::invalid_argument("maximum output must cover the requested output and be at most 10^6");
    }
    request.max_output_tokens = max_output;
    auto required = reservation(request);
    if (scheduling_.kv != KvPolicy::oracle || scheduling_.model_stop) {
        required = request.input_tokens + max_output - 1;
    }
    if (required > limits_.kv_tokens) {
        throw std::invalid_argument("request requires more KV tokens than the engine capacity");
    }
    if (limits_.prefill_chunk_tokens == 0 && !scheduling_.adaptive_prefill &&
        request.input_tokens > limits_.step_tokens) {
        throw std::invalid_argument("request prompt exceeds the step token budget");
    }
    requests_.push_back(request);
    return requests_.size() - 1;
}

Run Engine::run(Policy policy, bool trace, QuboSnapshot* snapshot) {
    const auto selector = make_admission(scheduling_.admission);
    switch (policy) {
        case Policy::fcfs: return run(FcfsPolicy{}, *selector, trace, snapshot);
        case Policy::static_batch: return run(StaticPolicy{}, *selector, trace, snapshot);
        case Policy::continuous: return run(ContinuousPolicy{}, *selector, trace, snapshot);
    }
    throw std::invalid_argument("unknown batching policy");
}

Run Engine::run(const BatchingPolicy& batching, const AdmissionPolicy& admission,
                bool trace, QuboSnapshot* snapshot) {
    const FifoPolicy fifo;
    const AdmissionPolicy& selector = batching.strictOrder() ? static_cast<const AdmissionPolicy&>(fifo) : admission;
    backend_.reset();
    if (snapshot) *snapshot = {};
    Run result;
    result.requests.resize(requests_.size());
    if (requests_.empty()) {
        return result;
    }

    std::vector<std::size_t> arrivals(requests_.size());
    std::iota(arrivals.begin(), arrivals.end(), std::size_t{0});
    std::stable_sort(arrivals.begin(), arrivals.end(), [&](auto lhs, auto rhs) {
        return requests_[lhs].arrival_us < requests_[rhs].arrival_us;
    });
    const Time first_arrival = requests_[arrivals.front()].arrival_us;
    Time now = first_arrival;
    const auto slots = batching.slots(limits_.batch_size);
    if (slots < 1 || slots > limits_.batch_size) throw std::logic_error("invalid batch capacity");
    const auto batch_limit = static_cast<std::size_t>(slots);
    std::size_t next_arrival = 0;
    std::deque<std::size_t> waiting;
    std::vector<std::size_t> active;
    std::vector<RequestState> states;
    states.reserve(requests_.size());
    for (const auto& request : requests_) states.emplace_back(request);
    KVCacheManager kv(limits_.kv_tokens, requests_.size());
    LengthHistory estimates;
    std::deque<TokenCount> history;
    std::vector<Time> gaps;
    double idle_area = 0;
    double paused_area = 0;
    Time previous_decode = 0;
    Time previous_prefill = 0;
    Time cumulative_prefill = 0;
    Time charged_planning = 0;
    bool drain_oldest = false;
    const bool expandable = scheduling_.kv == KvPolicy::dynamic || scheduling_.kv == KvPolicy::predicted;
    const auto predicted_output = [&](std::size_t id) -> TokenCount {
        return predict_length(requests_[id], scheduling_, history);
    };
    const auto emit_event = [&](Time time, std::size_t id, const char* type, TokenCount tokens) {
        if (trace) result.events.push_back({time, id, type, tokens, kv.used(), kv.reserved()});
    };

    while (next_arrival < arrivals.size() || !waiting.empty() || !active.empty()) {
        if (active.empty() && waiting.empty()) {
            now = std::max(now, requests_[arrivals[next_arrival]].arrival_us);
        }
        while (next_arrival < arrivals.size() &&
               requests_[arrivals[next_arrival]].arrival_us <= now) {
            waiting.push_back(arrivals[next_arrival++]);
        }

        if (expandable && !active.empty()) {
            const auto needs_growth = [&](std::size_t id) {
                return states[id].ready() && kv.full(id);
            };
            if (std::count_if(active.begin(), active.end(), needs_growth) > kv.available()) {
                while (active.size() > 1) {
                    const auto id = active.back();
                    active.pop_back();
                    kv.release(id);
                    emit_event(now, id, "pause", states[id].cached());
                    backend_.release(id);
                    ++result.metrics.pauses;
                    states[id].pause(now);
                    waiting.push_front(id);
                }
                drain_oldest = true;
            }
            for (auto id : active) if (needs_growth(id)) kv.reserve(id, 1);
        }

        Batch batch;
        for (auto id : active) {
            if (states[id].ready()) batch.decode.push_back({id, states[id].cached(), 1, true});
        }
        const auto [live_limit, prefill_budget, chunk] = round_limits(
            limits_, scheduling_, batch_limit, batch.decode.size(), waiting.size(),
            previous_decode, previous_prefill);
        ++result.metrics.rounds;
        if (live_limit < batch_limit) ++result.metrics.reduced_limit_rounds;
        auto token_budget = prefill_budget;
        const auto waiting_before_admission = waiting.size();
        const char* blocked_by = "none";
        TokenCount prefill_tokens = 0;
        const auto schedule_prefill = [&](std::size_t id) {
            const auto& current = states[id];
            auto count = std::min(current.remaining(), token_budget);
            if (chunk > 0) count = std::min(count, chunk);
            batch.prefill.push_back({id, current.cached(), count,
                                     current.generated() == 0 && count == current.remaining()});
            token_budget -= count;
            prefill_tokens += count;
        };
        for (auto id : active) {
            if (token_budget > 0 && states[id].remaining() > 0) schedule_prefill(id);
        }

        const auto kv_need = [&](std::size_t id, TokenCount prediction) {
            const auto& state = states[id];
            const auto reserve = requests_[id].input_tokens + prediction - 1;
            return state.paused() ? std::max(reserve, requests_[id].input_tokens + state.generated()) : reserve;
        };
        const bool admit = !drain_oldest && (batching.allowRefill() || active.empty());
        if (!waiting.empty() && !admit) blocked_by = drain_oldest ? "recovery" : "batch_drain";
        if (admit && active.size() < live_limit && !waiting.empty() && token_budget > 0) {
            const auto start = std::chrono::steady_clock::now();
            const auto slots = live_limit - active.size();
            const bool oracle = scheduling_.kv == KvPolicy::oracle && !scheduling_.model_stop;
            SchedulingContext context{{}, {static_cast<TokenCount>(slots), token_budget, kv.available()},
                                      {static_cast<TokenCount>(batch_limit), limits_.step_tokens, limits_.kv_tokens},
                                      oracle};
            const auto count = std::min(waiting.size(), selector.window(waiting.size(), slots));
            context.candidates.reserve(count);
            for (std::size_t j = 0; j < count; ++j) {
                const auto id = waiting[j];
                const auto& request = requests_[id];
                const auto& current = states[id];
                auto tokens = current.remaining();
                if (chunk > 0 || current.paused()) tokens = std::min(tokens, chunk > 0 ? chunk : token_budget);
                const auto prediction = predicted_output(id);
                const auto rank_length = oracle ? prediction : estimates.predict(request);
                context.candidates.push_back({id, tokens, kv_need(id, prediction), prediction,
                                              now - request.arrival_us, chunk > 0 || current.paused(),
                                              current.paused(), rank_length});
            }
            auto plan = selector.plan(context);
            if (plan.planned) {
                const auto took = std::chrono::ceil<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - start).count();
                auto& sample = plan.snapshot;
                if (snapshot && sample.candidates.size() > snapshot->candidates.size() &&
                    std::find(sample.assignment.begin(), sample.assignment.end(), 0) != sample.assignment.end()) {
                    sample.time_us = now;
                    *snapshot = std::move(sample);
                }
                ++result.metrics.planning_calls;
                if (plan.fallback) ++result.metrics.planning_fallbacks;
                result.metrics.planning_us += took;
                if (scheduling_.charge_planning) {
                    if (took > std::numeric_limits<Time>::max() - now)
                        throw std::overflow_error("planning clock overflow");
                    idle_area += static_cast<double>(kv.reserved() - kv.used()) * static_cast<double>(took);
                    now += took;
                    charged_planning += took;
                }
            }
            // The policy cannot mutate queues, KV allocations or request progress.
            for (auto id : plan.selected_ids) {
                const auto it = std::find(waiting.begin(), waiting.end(), id);
                if (it == waiting.end() || active.size() >= live_limit || token_budget <= 0)
                    throw std::logic_error("invalid selection or batch limit exceeded");
                auto& current = states[id];
                const bool resume = current.paused();
                if (chunk == 0 && !resume && current.remaining() > token_budget)
                    throw std::logic_error("admission exceeds token budget");
                const auto prediction = predicted_output(id);
                const auto required = kv_need(id, prediction);
                kv.reserve(id, required);
                waiting.erase(it);
                if (resume) {
                    paused_area += static_cast<double>(current.resume(now));
                } else {
                    current.admit(now);
                    result.requests[id].admitted_us = now;
                    result.requests[id].predicted_output = prediction;
                }
                emit_event(now, id, resume ? "resume" : "admit", required);
                active.push_back(id);
                schedule_prefill(id);
            }
            if (!waiting.empty() && active.size() < live_limit && token_budget > 0) {
                const auto id = waiting.front();
                if (chunk == 0 && !states[id].paused() && states[id].remaining() > token_budget) {
                    ++result.metrics.budget_blocked_rounds;
                    blocked_by = "token_budget";
                } else if (kv_need(id, predicted_output(id)) > kv.available()) {
                    ++result.metrics.kv_blocked_rounds;
                    blocked_by = "kv_capacity";
                }
            }
        }
        if (!waiting.empty() && active.size() >= live_limit) {
            ++result.metrics.batch_blocked_rounds;
            if (admit) blocked_by = "batch_limit";
        } else if (admit && !waiting.empty() && token_budget == 0) {
            ++result.metrics.budget_blocked_rounds;
            blocked_by = "token_budget";
        }
        if (batch.decode.empty() && batch.prefill.empty()) {
            throw std::logic_error("scheduler could not admit an individually feasible request");
        }

        const auto timing = backend_.execute(batch);
        if ((batch.decode.empty() ? timing.decode_us != 0 : timing.decode_us <= 0) ||
            (batch.prefill.empty() ? timing.prefill_us != 0 : timing.prefill_us <= 0)) {
            throw std::logic_error("backend returned invalid phase durations");
        }
        if (timing.decode_us > std::numeric_limits<Time>::max() - now ||
            timing.prefill_us > std::numeric_limits<Time>::max() - now - timing.decode_us) {
            throw std::overflow_error("simulation clock overflow");
        }
        const auto decode_end = now + timing.decode_us;
        const auto round_end = decode_end + timing.prefill_us;
        previous_decode = timing.decode_us;
        previous_prefill = timing.prefill_us;

        Step step{now, round_end, {}, {}, {}, kv.used(), kv.reserved(), timing.decode_us,
                  timing.prefill_us, prefill_tokens, waiting_before_admission,
                  live_limit, prefill_budget, chunk, blocked_by};
        // A phase grows all its sequences together, then releases finished KV.
        const auto complete_phase = [&](const std::vector<WorkItem>& items, bool prefill,
                                        Time done, std::vector<std::size_t>& trace_ids) {
            idle_area += static_cast<double>(kv.reserved() - kv.used()) *
                static_cast<double>(prefill ? timing.prefill_us : timing.decode_us);
            for (const auto& item : items) {
                const auto id = item.request_id;
                auto& current = states[id];
                auto& sample = result.requests[id];
                kv.append(id, item.input_tokens);
                if (prefill) {
                    sample.prefill_service_us += timing.prefill_us;
                    if (current.generated() > 0) sample.replay_us += timing.prefill_us;
                    result.metrics.recomputed_tokens += current.prefill(
                        item.input_tokens, done, cumulative_prefill, charged_planning);
                    if (item.emits_token) sample.first_token_us = done;
                } else {
                    const auto gap = current.decode(done);
                    sample.own_decode_us += timing.decode_us;
                    gaps.push_back(gap);
                    result.metrics.max_inter_token_gap_us = std::max(result.metrics.max_inter_token_gap_us, gap);
                }
                emit_event(done, id, prefill ? "prefill" : "decode", item.input_tokens);
                if (item.emits_token) {
                    emit_event(done, id, "token", current.generated());
                    const auto& request = requests_[id];
                    const bool stop = scheduling_.model_stop
                        ? (current.generated() >= request.max_output_tokens || backend_.stopped(id))
                        : current.generated() == request.output_tokens;
                    if (stop) current.finish();
                }
                if (trace) trace_ids.push_back(id);
            }
            step.kv_peak_tokens = std::max(step.kv_peak_tokens, kv.used());
            for (const auto& item : items) {
                const auto id = item.request_id;
                const auto& current = states[id];
                if (!current.finished()) continue;
                auto& sample = result.requests[id];
                sample.finished_us = done;
                sample.output_tokens = current.generated();
                const Time all_prefill = cumulative_prefill - current.firstPrefill();
                sample.prefill_between_tokens_us = all_prefill - sample.replay_us;
                sample.planning_between_tokens_us = charged_planning - current.firstPlanning();
                sample.other_decode_us = done - sample.first_token_us - all_prefill
                    - sample.own_decode_us - sample.planning_between_tokens_us;
                kv.release(id);
                estimates.observe(requests_[id].input_tokens, current.generated());
                if (scheduling_.kv == KvPolicy::predicted) {
                    if (history.size() == 128) history.pop_front();
                    history.push_back(current.generated());
                }
                emit_event(done, id, "finish", current.generated());
                backend_.release(id);
                if (trace) step.finished.push_back(id);
            }
        };
        complete_phase(batch.decode, false, decode_end, step.decode);
        cumulative_prefill += timing.prefill_us;
        complete_phase(batch.prefill, true, round_end, step.prefill);
        active.erase(std::remove_if(active.begin(), active.end(), [&](auto id) {
            return states[id].finished();
        }), active.end());
        if (active.empty()) drain_oldest = false;
        result.metrics.peak_kv_tokens = std::max(result.metrics.peak_kv_tokens, step.kv_peak_tokens);
        result.metrics.peak_reserved_tokens = std::max(result.metrics.peak_reserved_tokens,
                                                       step.kv_reserved_tokens);
        if (trace) {
            result.steps.push_back(std::move(step));
        }
        now = round_end;
    }

    if (kv.reserved() || kv.used()) throw std::logic_error("unreleased KV");
    result.metrics.makespan_us = now - first_arrival;
    summarize(result, requests_, gaps, idle_area, paused_area);
    return result;
}

namespace {
void summarize(Run& result, const std::vector<Request>& requests, std::vector<Time>& gaps,
               double idle_area, double paused_area) {
    auto& metrics = result.metrics;
    std::vector<Time> ttft_samples;
    std::vector<Time> latency_samples;
    ttft_samples.reserve(requests.size());
    latency_samples.reserve(requests.size());
    for (std::size_t id = 0; id < requests.size(); ++id) {
        const auto& request = requests[id];
        const auto& sample = result.requests[id];
        metrics.generated_tokens += sample.output_tokens;
        metrics.mean_ttft_ms += static_cast<double>(sample.first_token_us - request.arrival_us);
        metrics.mean_latency_ms += static_cast<double>(sample.finished_us - request.arrival_us);
        ttft_samples.push_back(sample.first_token_us - request.arrival_us);
        latency_samples.push_back(sample.finished_us - request.arrival_us);
        metrics.mean_queue_ms += static_cast<double>(sample.admitted_us - request.arrival_us);
        metrics.mean_prefill_service_ms += static_cast<double>(sample.prefill_service_us);
        if (sample.output_tokens > 1) {
            metrics.mean_prefill_per_output_gap_ms +=
                static_cast<double>(sample.prefill_between_tokens_us) /
                static_cast<double>(sample.output_tokens - 1);
            metrics.mean_tpot_ms += static_cast<double>(sample.finished_us - sample.first_token_us)
                                    / static_cast<double>(sample.output_tokens - 1);
            ++metrics.tpot_samples;
        }
    }
    metrics.throughput = 1e6 * static_cast<double>(metrics.generated_tokens)
                         / static_cast<double>(metrics.makespan_us);
    const double microseconds_per_mean_ms = 1000.0 * static_cast<double>(requests.size());
    metrics.mean_ttft_ms /= microseconds_per_mean_ms;
    metrics.mean_latency_ms /= microseconds_per_mean_ms;
    metrics.mean_waiting = (paused_area + metrics.mean_queue_ms) / static_cast<double>(metrics.makespan_us);
    metrics.mean_queue_ms /= microseconds_per_mean_ms;
    metrics.mean_prefill_service_ms /= microseconds_per_mean_ms;
    metrics.p95_ttft_ms = nearest_rank_ms(ttft_samples, 95);
    metrics.p99_latency_ms = nearest_rank_ms(latency_samples, 99);
    if (!gaps.empty()) metrics.p99_gap_ms = nearest_rank_ms(gaps, 99);
    metrics.mean_idle_reservation = idle_area / static_cast<double>(metrics.makespan_us);
    if (metrics.tpot_samples > 0) {
        metrics.mean_tpot_ms /= 1000.0 * static_cast<double>(metrics.tpot_samples);
        metrics.mean_prefill_per_output_gap_ms /= 1000.0 * static_cast<double>(metrics.tpot_samples);
    }
}
}  // namespace

}  // namespace llm_sim
