#include "llm_sim/engine.hpp"
#include "llm_sim/qubo.hpp"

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

struct ActiveRequest {
    std::size_t id;
    TokenCount generated = 0;
    TokenCount cached = 0;
    Time last_token_us = 0;
    TokenCount reserved = 0;
    bool previously_admitted = false;
    bool finished = false;
    Time paused_at = 0;
    TokenCount replay_cached = 0;
    Time prefill_at_first = 0;
    Time planning_at_first = 0;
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
    const auto batch_limit = static_cast<std::size_t>(
        policy == Policy::fcfs ? 1 : limits_.batch_size);
    std::size_t next_arrival = 0;
    std::deque<std::size_t> waiting;
    std::vector<ActiveRequest> active;
    std::vector<ActiveRequest> paused(requests_.size());
    std::deque<TokenCount> history;
    std::vector<Time> gaps;
    TokenCount reserved = 0;
    TokenCount used = 0;
    double idle_area = 0;
    double paused_area = 0;
    Time previous_decode = 0;
    Time previous_prefill = 0;
    Time cumulative_prefill = 0;
    Time charged_planning = 0;
    bool drain_oldest = false;
    const bool expandable = scheduling_.kv == KvPolicy::dynamic || scheduling_.kv == KvPolicy::predicted;
    const auto replay_target = [&](const ActiveRequest& current) {
        return requests_[current.id].input_tokens + std::max<TokenCount>(0, current.generated - 1);
    };
    const auto predicted_output = [&](std::size_t id) -> TokenCount {
        return predict_length(requests_[id], scheduling_, history);
    };
    const auto emit_event = [&](Time time, std::size_t id, const char* type, TokenCount tokens) {
        if (trace) result.events.push_back({time, id, type, tokens, used, reserved});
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
            const auto needs_growth = [&](const ActiveRequest& current) {
                return current.generated > 0 && current.cached == replay_target(current) &&
                       current.cached == current.reserved;
            };
            if (std::count_if(active.begin(), active.end(), needs_growth) > limits_.kv_tokens - reserved) {
                // Make progress on the oldest resident sequence before admitting or restoring others.
                for (std::size_t i = active.size(); i > 1; --i) {
                    auto current = active[i - 1];
                    used -= current.cached;
                    reserved -= current.reserved;
                    emit_event(now, current.id, "pause", current.cached);
                    backend_.release(current.id);
                    ++result.metrics.pauses;
                    current.replay_cached = current.cached;
                    current.cached = 0;
                    current.reserved = 0;
                    current.previously_admitted = true;
                    current.paused_at = now;
                    paused[current.id] = current;
                    waiting.push_front(current.id);
                }
                active.resize(1);
                drain_oldest = true;
            }
            for (auto& current : active) {
                if (needs_growth(current)) {
                    ++current.reserved;
                    ++reserved;
                }
            }
        }

        Batch batch;
        std::vector<std::size_t> decode_indices;
        std::vector<std::size_t> prefill_indices;
        for (std::size_t i = 0; i < active.size(); ++i) {
            const auto& request = active[i];
            if (request.generated > 0 && request.cached == replay_target(request)) {
                batch.decode.push_back({request.id, request.cached, 1, true});
                decode_indices.push_back(i);
            }
        }
        const auto [live_limit, prefill_budget, chunk] = round_limits(
            limits_, scheduling_, batch_limit, decode_indices.size(), waiting.size(),
            previous_decode, previous_prefill);
        ++result.metrics.rounds;
        if (live_limit < batch_limit) ++result.metrics.reduced_limit_rounds;
        auto token_budget = prefill_budget;
        const auto waiting_before_admission = waiting.size();
        const char* blocked_by = "none";
        TokenCount prefill_tokens = 0;
        const auto schedule_prefill = [&](std::size_t i) {
            const auto& current = active[i];
            const auto remaining = replay_target(current) - current.cached;
            auto count = remaining;
            if (chunk > 0 || current.previously_admitted) {
                count = std::min(count, token_budget);
                if (chunk > 0) count = std::min(count, chunk);
            }
            batch.prefill.push_back({current.id, current.cached, count, current.generated == 0 && count == remaining});
            prefill_indices.push_back(i);
            token_budget -= count;
            prefill_tokens += count;
        };
        for (std::size_t i = 0; i < active.size() && token_budget > 0; ++i) {
            if (active[i].cached < replay_target(active[i])) {
                schedule_prefill(i);
            }
        }
        const auto need = [&](std::size_t id, TokenCount prediction) {
            return std::max(requests_[id].input_tokens + prediction - 1,
                            requests_[id].input_tokens + paused[id].generated);
        };
        const auto kv_need = [&](std::size_t id, TokenCount prediction) {
            return paused[id].previously_admitted ? need(id, prediction)
                : requests_[id].input_tokens + prediction - 1;
        };
        const auto admit_request = [&](std::size_t id) {
            auto current = paused[id];
            current.id = id;
            const auto prediction = predicted_output(id);
            current.reserved = kv_need(id, prediction);
            if (!current.previously_admitted) {
                result.requests[id].admitted_us = now;
                result.requests[id].predicted_output = prediction;
            } else {
                paused_area += static_cast<double>(now - current.paused_at);
            }
            reserved += current.reserved;
            emit_event(now, id, current.previously_admitted ? "resume" : "admit", current.reserved);
            active.push_back(current);
            schedule_prefill(active.size() - 1);
        };
        const bool admit = !drain_oldest && (policy == Policy::continuous || active.empty());
        if (!waiting.empty() && !admit) blocked_by = drain_oldest ? "recovery" : "batch_drain";
        if (policy != Policy::fcfs && admit && active.size() < live_limit && !waiting.empty() && token_budget > 0 &&
            scheduling_.admission != Admission::fifo &&
            !paused[waiting.front()].previously_admitted &&
            now - requests_[waiting.front()].arrival_us < 200'000) {
            const auto start = std::chrono::steady_clock::now();
            std::vector<Candidate> candidates;
            const auto candidate_count = std::min<std::size_t>(6, waiting.size());
            for (std::size_t j = 0; j < candidate_count; ++j) {
                const auto id = waiting[j];
                auto tokens = replay_target({id, paused[id].generated});
                if (chunk > 0 || paused[id].previously_admitted) tokens = std::min(tokens, chunk > 0 ? chunk : token_budget);
                const auto age = static_cast<double>(now - requests_[id].arrival_us);
                const auto prediction = predicted_output(id);
                candidates.push_back({tokens, kv_need(id, prediction),
                    (1.0 + age / 5000.0) / (1.0 + static_cast<double>(prediction) / 128.0)});
            }
            const std::array<Resources, 2> capacities{{
                {static_cast<TokenCount>(live_limit - active.size()), token_budget, limits_.kv_tokens - reserved},
                {static_cast<TokenCount>(batch_limit), limits_.step_tokens, limits_.kv_tokens}
            }};
            auto assignment = plan_batches(candidates, capacities, scheduling_.admission == Admission::qubo);
            if (!feasible(candidates, capacities, assignment)) {
                assignment = plan_batches(candidates, capacities, false);
                ++result.metrics.planning_fallbacks;
            }
            const auto took = std::chrono::ceil<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
            if (snapshot && scheduling_.admission == Admission::qubo &&
                candidates.size() > snapshot->candidates.size() &&
                std::find(assignment.begin(), assignment.end(), 0) != assignment.end()) {
                snapshot->time_us = now;
                snapshot->ids.assign(waiting.begin(), waiting.begin() + static_cast<std::ptrdiff_t>(candidate_count));
                snapshot->candidates = candidates;
                snapshot->capacities = capacities;
                snapshot->assignment = assignment;
            }
            ++result.metrics.planning_calls;
            result.metrics.planning_us += took;
            if (scheduling_.charge_planning) {
                if (took > std::numeric_limits<Time>::max() - now) throw std::overflow_error("planning clock overflow");
                idle_area += static_cast<double>(reserved - used) * static_cast<double>(took);
                now += took;
                charged_planning += took;
            }
            std::size_t position = 0;
            for (int bin : assignment) {
                if (bin == 0) {
                    const auto id = waiting[position];
                    waiting.erase(waiting.begin() + static_cast<std::ptrdiff_t>(position));
                    admit_request(id);
                } else {
                    ++position;
                }
            }
        }
        while (admit && active.size() < live_limit && !waiting.empty() && token_budget > 0) {
            const auto id = waiting.front();
            if (chunk == 0 && !paused[id].previously_admitted && requests_[id].input_tokens > token_budget) {
                ++result.metrics.budget_blocked_rounds;
                blocked_by = "token_budget";
                break;
            }
            if (kv_need(id, predicted_output(id)) > limits_.kv_tokens - reserved) {
                ++result.metrics.kv_blocked_rounds;
                blocked_by = "kv_capacity";
                break;
            }
            waiting.pop_front();
            admit_request(id);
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

        Step step{now, round_end, {}, {}, {}, used, reserved, timing.decode_us,
                  timing.prefill_us, prefill_tokens, waiting_before_admission,
                  live_limit, prefill_budget, chunk, blocked_by};
        // A phase grows all its sequences together, then releases finished KV.
        const auto complete_phase = [&](const std::vector<std::size_t>& indices,
                                        const std::vector<WorkItem>& items, bool prefill,
                                        Time done, std::vector<std::size_t>& trace_ids) {
            idle_area += static_cast<double>(reserved - used) *
                static_cast<double>(prefill ? timing.prefill_us : timing.decode_us);
            for (std::size_t i = 0; i < indices.size(); ++i) {
                auto& current = active[indices[i]];
                const auto appended = items[i].input_tokens;
                used += appended;
                current.cached += appended;
                auto& sample = result.requests[current.id];
                if (prefill) {
                    sample.prefill_service_us += timing.prefill_us;
                    if (current.generated > 0) sample.replay_us += timing.prefill_us;
                    if (current.replay_cached > items[i].context_tokens) {
                        result.metrics.recomputed_tokens += std::min(
                            appended, current.replay_cached - items[i].context_tokens);
                    }
                    if (items[i].emits_token) {
                        current.generated = 1;
                        sample.first_token_us = done;
                        current.prefill_at_first = cumulative_prefill;
                        current.planning_at_first = charged_planning;
                        current.last_token_us = done;
                    }
                } else {
                    const auto gap = done - current.last_token_us;
                    sample.own_decode_us += timing.decode_us;
                    gaps.push_back(gap);
                    result.metrics.max_inter_token_gap_us = std::max(
                        result.metrics.max_inter_token_gap_us, gap);
                    current.last_token_us = done;
                    ++current.generated;
                }
                emit_event(done, current.id, prefill ? "prefill" : "decode", appended);
                if (items[i].emits_token) {
                    emit_event(done, current.id, "token", current.generated);
                    const auto& request = requests_[current.id];
                    current.finished = scheduling_.model_stop
                        ? (current.generated >= request.max_output_tokens || backend_.stopped(current.id))
                        : current.generated == request.output_tokens;
                }
                if (trace) {
                    trace_ids.push_back(current.id);
                }
            }
            if (used > reserved || reserved > limits_.kv_tokens) {
                throw std::logic_error("KV capacity invariant violated");
            }
            step.kv_peak_tokens = std::max(step.kv_peak_tokens, used);
            for (auto i : indices) {
                const auto& current = active[i];
                if (current.finished) {
                    auto& sample = result.requests[current.id];
                    sample.finished_us = done;
                    sample.output_tokens = current.generated;
                    // Cumulative clocks keep counting while an evicted request is off the active list.
                    const Time all_prefill = cumulative_prefill - current.prefill_at_first;
                    sample.prefill_between_tokens_us = all_prefill - sample.replay_us;
                    sample.planning_between_tokens_us = charged_planning - current.planning_at_first;
                    sample.other_decode_us = done - sample.first_token_us - all_prefill
                        - sample.own_decode_us - sample.planning_between_tokens_us;
                    used -= current.cached;
                    reserved -= current.reserved;
                    if (scheduling_.kv == KvPolicy::predicted) {
                        if (history.size() == 128) history.pop_front();
                        history.push_back(current.generated);
                    }
                    emit_event(done, current.id, "finish", current.generated);
                    backend_.release(current.id);
                    if (trace) {
                        step.finished.push_back(current.id);
                    }
                }
            }
        };
        complete_phase(decode_indices, batch.decode, false, decode_end, step.decode);
        cumulative_prefill += timing.prefill_us;
        complete_phase(prefill_indices, batch.prefill, true, round_end, step.prefill);
        active.erase(std::remove_if(active.begin(), active.end(), [&](const auto& request) {
            return request.finished;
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
