#include "llm_sim/engine.hpp"
#include "llm_sim/qubo.hpp"
#include "llm_sim/scheduler.hpp"
#include "llm_sim/request.hpp"
#include "llm_sim/kv_cache.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

using namespace llm_sim;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_refill_and_latency() {
    SimulatedBackend backend;
    Engine engine({11, 2, 10}, backend);
    engine.submit({0, 4, 4});
    engine.submit({0, 2, 2});
    engine.submit({300, 3, 2});

    const auto continuous = engine.run(Policy::continuous, true);
    const auto fcfs = engine.run(Policy::fcfs, true);
    const auto static_batch = engine.run(Policy::static_batch, true);
    check(continuous.steps.size() == 4, "continuous should finish in four rounds");
    check(continuous.steps[0].end_us == 274, "two prompts share a single prefill launch");
    check(continuous.requests[1].finished_us == 1204, "request 2 finishes at the first decode");
    check(continuous.steps[2].start_us == 1204 &&
          continuous.steps[2].decode == std::vector<std::size_t>{0} &&
          continuous.steps[2].prefill == std::vector<std::size_t>{2},
          "request 3 refills the batch while request 1 is decoding");
    check(continuous.requests[2].first_token_us == 2306 &&
          continuous.requests[2].finished_us == 3236, "phase completion timestamps");
    check(continuous.metrics.generated_tokens == 8 && fcfs.metrics.generated_tokens == 8,
          "policies must produce the same number of tokens");
    check(continuous.metrics.peak_kv_tokens == 11 && continuous.metrics.peak_reserved_tokens == 11,
          "KV reaches the capacity at phase completion");
    check(std::abs(continuous.metrics.mean_ttft_ms - (0.274 + 0.274 + 2.006) / 3) < 1e-9,
          "TTFT includes waiting");
    check(std::abs(continuous.metrics.mean_tpot_ms - (2.962 / 3 + 0.930 + 0.930) / 3) < 1e-9,
          "TPOT averages per-request output intervals");
    check(fcfs.requests[1].admitted_us == fcfs.requests[0].finished_us,
          "FCFS completes the previous request before admission");
    check(continuous.metrics.throughput > fcfs.metrics.throughput, "batch throughput");
    check(static_batch.requests[2].admitted_us == 2884 &&
          static_batch.requests[2].admitted_us == static_batch.requests[0].finished_us &&
          static_batch.requests[1].finished_us == continuous.requests[1].finished_us,
          "static batch drops finished work but refills only after the cohort drains");
    check(static_batch.metrics.generated_tokens == 8 &&
          std::abs(static_batch.metrics.p95_ttft_ms - 2.846) < 1e-9 &&
          std::abs(static_batch.metrics.p99_latency_ms - 3.686) < 1e-9,
          "nearest-rank percentiles include the late-arriving request");
}

void check_chunked_prefill() {
    SimulatedBackend backend;
    Engine engine({20, 2, 5, 3}, backend);
    engine.submit({0, 2, 4});
    engine.submit({260, 7, 2});
    const auto run = engine.run(Policy::continuous, true);

    check(run.steps.size() == 6 &&
          run.steps[2].decode == std::vector<std::size_t>{0} &&
          run.steps[2].prefill == std::vector<std::size_t>{1} &&
          run.steps[2].prefill_tokens == 3 &&
          run.steps[3].prefill_tokens == 3 &&
          run.steps[4].prefill_tokens == 1,
          "a prompt longer than the step budget runs in chunks alongside decode");
    check(run.requests[0].finished_us == 3040 &&
          run.requests[0].prefill_between_tokens_us == 262 &&
          run.metrics.max_inter_token_gap_us == 1102,
          "charge prefill interference only between two outputs of the same request");
    check(run.requests[1].first_token_us == 3556 &&
          run.requests[1].finished_us == 4396 &&
          run.requests[1].prefill_service_us == 778 &&
          run.metrics.peak_kv_tokens == 8,
          "emit the first output only after the full prompt, growing KV per chunk");
}

void check_capacity_and_fifo() {
    SimulatedBackend backend;
    Engine engine({9, 4, 6}, backend);
    engine.submit({0, 3, 4});       // Six reserved, three used after prefill.
    engine.submit({100, 3, 3});     // Five reserved, so waits despite current use fitting.
    engine.submit({150, 1, 1});     // Fits alone but does not overtake request 2.
    const auto run = engine.run(Policy::continuous, true);
    check(run.requests[1].admitted_us == run.requests[0].finished_us &&
          run.requests[2].admitted_us == run.requests[1].admitted_us,
          "admission enforces reservation and FIFO ordering");
    check(run.metrics.tpot_samples == 2, "a single output has no generation interval");

    Engine token_limited({100, 4, 4}, backend);
    token_limited.submit({0, 4, 2});
    token_limited.submit({0, 4, 1});
    const auto limited = token_limited.run(Policy::continuous, true);
    check(limited.requests[1].admitted_us == limited.requests[0].finished_us,
          "one decode token leaves insufficient budget for the second prefill");
}

void check_arrivals_and_validation() {
    SimulatedBackend backend;
    Engine engine({4, 2, 4}, backend);
    check(engine.run(Policy::fcfs).metrics.generated_tokens == 0, "empty workload");
    engine.submit({4000, 4, 1});
    engine.submit({500, 4, 1});
    const auto run = engine.run(Policy::continuous, true);
    check(run.requests[1].admitted_us == 500 && run.requests[0].admitted_us == 4000 &&
          run.metrics.makespan_us == 3766, "idle time and out-of-order arrivals");
    check(run.metrics.tpot_samples == 0, "TPOT absent for single outputs");

    bool rejected = false;
    try {
        engine.submit({0, 4, 2});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "reject work that can never fit");
}

void check_unknown_outputs_and_recovery() {
    SimulatedBackend backend;
    const auto run_case = [&](TokenCount first_length) {
        Scheduling config;
        config.kv = KvPolicy::dynamic;
        Engine engine({8, 2, 6, 2}, backend, config);
        engine.submit({0, 3, first_length, 6});
        engine.submit({0, 3, 6, 6});
        return engine.run(Policy::continuous, true);
    };
    const auto full = run_case(6);
    const auto short_run = run_case(2);
    check(full.metrics.pauses == 1 && full.metrics.recomputed_tokens == 4,
          "capacity pressure pauses a sequence and charges for replay");
    check(full.metrics.generated_tokens == 12 && full.metrics.peak_kv_tokens == 8,
          "restored requests complete within KV capacity");
    check(full.events.back().used == 0 && full.events.back().reserved == 0, "KV fully released");
    std::size_t compared = 0;
    for (const auto& event : short_run.events) {
        if (event.request_id == 0 && std::string(event.type) == "finish") break;
        const auto& reference = full.events.at(compared++);
        check(event.time_us == reference.time_us && event.request_id == reference.request_id &&
              std::string(event.type) == reference.type && event.tokens == reference.tokens,
              "decisions before the first changed stop event cannot read its eventual length");
    }
    check(compared > 5, "compare several events before the earliest divergent stop");
}

void check_policy_combinations() {
    SimulatedBackend backend;
    for (auto mode : {Admission::greedy, Admission::qubo, Admission::backfill, Admission::predicted_short}) {
        Scheduling config;
        config.kv = KvPolicy::maximum;
        config.admission = mode;
        Engine engine({}, backend, config);
        engine.submit({0, 1, 2, 128});
        engine.submit({10, 1, 100, 128});
        engine.submit({11, 1, 1, 1});
        const auto run = engine.run(Policy::fcfs);
        check(run.metrics.planning_calls == 0 &&
              run.requests[1].admitted_us == run.requests[0].finished_us &&
              run.requests[2].admitted_us == run.requests[1].finished_us,
              "FCFS must not be reordered by a batch planner");
    }
    Scheduling config;
    config.adaptive_batch = true;
    Engine engine({}, backend, config);
    for (int i = 0; i < 20; ++i) engine.submit({0, 4, i == 0 ? 2 : 6});
    const auto run = engine.run(Policy::continuous, true);
    check(run.metrics.reduced_limit_rounds > 0 && run.steps.at(2).live_limit == 8 &&
          run.steps.at(2).decode.size() == 11 && run.steps.at(2).prefill.empty(),
          "throttling only delays new admissions");
}

template<class F>
void expect_rejection(F action) {
    try { action(); } catch (const std::logic_error&) { return; }
    throw std::runtime_error("expected rejection");
}

void check_fusion() {
    SimulatedBackend backend;
    Engine engine({9, 4, 6}, backend);
    engine.submit({0, 3, 4});
    engine.submit({100, 3, 3});
    engine.submit({150, 1, 1});
    ContinuousPolicy batching;
    const auto fifo = engine.run(batching, FifoPolicy{});
    const auto fill = engine.run(batching, BackfillPolicy{});
    check(fill.requests[2].admitted_us < fifo.requests[2].admitted_us, "backfill bypass");
    check(engine.run(StaticPolicy{}, BackfillPolicy{}).requests[2].admitted_us ==
          fifo.requests[2].admitted_us, "static drains batch first");
    check(engine.run(FcfsPolicy{}, BackfillPolicy{}).metrics.makespan_us == engine.run(Policy::fcfs).metrics.makespan_us,
          "injected policy cannot override FCFS");
    SchedulingContext ctx{{{0, 4, 1, 3, 79999, false, false, 3},
                           {1, 1, 1, 1, 100, false, false, 1}}, {1, 2, 8}, {}, true};
    check(BackfillPolicy{}.plan(ctx).selected_ids == std::vector<std::size_t>{1}, "budget bypass");
    ctx.candidates[0].age = 80000;
    check(BackfillPolicy{}.plan(ctx).selected_ids.empty(), "80 ms guard");
    ctx.free[1] = 5;
    check(ShortFirstPolicy{true}.plan(ctx).selected_ids.front() == 0, "short age guard");
    ctx.candidates[0].age = 0;
    check(ShortFirstPolicy{true}.plan(ctx).selected_ids.front() == 1, "true short");
    expect_rejection([&] { engine.run(batching, ShortFirstPolicy{false}); });
    struct Duplicate final : AdmissionPolicy {
        AdmissionPlan plan(const SchedulingContext&) const override {
            AdmissionPlan result;
            result.selected_ids = {0, 0};
            return result;
        }
    };
    expect_rejection([&] { engine.run(batching, Duplicate{}); });
    Scheduling config;
    config.kv = KvPolicy::maximum;
    for (auto length : {1, 20}) {
        Engine online({512, 1, 256}, backend, config);
        online.submit({0, 2, 3, 32});
        online.submit({5000, 128, length, 32});
        online.submit({5000, 2, 10, 32});
        auto run = online.run(batching, ShortFirstPolicy{false});
        check(run.requests[2].admitted_us == 5000, "past observations only, no true length");
        expect_rejection([&] { online.run(batching, ShortFirstPolicy{true}); });
    }
    KVCacheManager cache(5, 2);
    cache.reserve(0, 3);
    cache.reserve(1, 2);
    expect_rejection([&] { cache.append(1, 3); });
    expect_rejection([&] { cache.reserve(0, 1); });
    cache.release(0);
    expect_rejection([&] { cache.release(0); });
    RequestState state({0, 2, 2});
    state.admit(0);
    state.prefill(1, 1, 1, 0);
    expect_rejection([&] { state.decode(2); });
    state.prefill(1, 2, 2, 0);
    state.pause(3);
    state.resume(4);
    check(state.prefill(2, 5, 4, 0) == 2 && state.generated() == 1, "replay without extra token");
    state.decode(6);
    state.finish();
    expect_rejection([&] { state.decode(7); });
    check(fifo.metrics.makespan_us == engine.run(batching, FifoPolicy{}).metrics.makespan_us,
          "run-local queues and progress");
}

void check_qubo() {
    const std::vector<Candidate> jobs{{3, 4, 5}, {2, 2, 4}, {2, 3, 4}};
    const std::array<Resources, 2> capacities{{{2, 4, 5}, {2, 4, 5}}};
    const auto baseline = plan_batches(jobs, capacities, false);
    const auto result = plan_batches(jobs, capacities, true);
    const auto exact = exact_batches(jobs, capacities);
    check(std::abs(objective(jobs, exact) + 10.5) < 1e-9, "exact QUBO example objective");
    check(feasible(jobs, capacities, result) && objective(jobs, result) <= objective(jobs, baseline) &&
          objective(jobs, result) >= objective(jobs, exact), "QUBO candidate stays feasible");
}

}  // namespace

int main() {
    try {
        check_refill_and_latency();
        check_chunked_prefill();
        check_capacity_and_fifo();
        check_arrivals_and_validation();
        check_unknown_outputs_and_recovery();
        check_policy_combinations();
        check_qubo();
        check_fusion();
        std::cout << "All engine tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
