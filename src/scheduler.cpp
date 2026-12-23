#include "llm_sim/scheduler.hpp"

#include <stdexcept>

namespace llm_sim {
namespace {

// Mu-yin's 80 ms head protection is re-evaluated after each choice.
constexpr Time bypass_limit_us = 80'000;

bool fits(const CandidateView& job, const Resources& free) {
    return free[0] > 0 && free[1] > 0 && (job.splittable || job.tokens <= free[1])
        && job.kv <= free[2];
}

void select(AdmissionPlan& result, Resources& free, const CandidateView& job) {
    result.selected_ids.push_back(job.id);
    --free[0];
    free[1] -= std::min(job.tokens, free[1]);
    free[2] -= job.kv;
}

enum class Order { fifo, backfill, shortest };

AdmissionPlan choose(const SchedulingContext& ctx, Order order) {
    AdmissionPlan result;
    auto free = ctx.free;
    const auto& jobs = ctx.candidates;
    std::vector<bool> taken(jobs.size());
    std::size_t head = 0;
    while (free[0] && free[1]) {
        while (head < jobs.size() && taken[head]) ++head;
        if (head == jobs.size()) break;
        auto best = jobs.size();
        const bool protect = jobs[head].resuming || jobs[head].age >= bypass_limit_us;
        const auto end = protect || order == Order::fifo ? head + 1 : jobs.size();
        for (auto i = head; i < end; ++i) {
            if (taken[i] || !fits(jobs[i], free)) continue;
            if (best == jobs.size() || jobs[i].rank_length < jobs[best].rank_length) best = i;
            if (order != Order::shortest) break;
        }
        if (best == jobs.size()) break;
        select(result, free, jobs[best]);
        taken[best] = true;
    }
    return result;
}
} // namespace

AdmissionPlan FifoPolicy::plan(const SchedulingContext& ctx) const {
    return choose(ctx, Order::fifo);
}

AdmissionPlan BackfillPolicy::plan(const SchedulingContext& ctx) const {
    return choose(ctx, Order::backfill);
}

AdmissionPlan ShortFirstPolicy::plan(const SchedulingContext& ctx) const {
    if (oracle_ != ctx.oracle)
        throw std::invalid_argument("short needs oracle KV; predicted-short needs maximum, dynamic or predicted KV");
    return choose(ctx, Order::shortest);
}

AdmissionPlan PlannerPolicy::plan(const SchedulingContext& ctx) const {
    const auto& jobs = ctx.candidates;
    if (jobs.empty() || jobs.front().resuming || jobs.front().age >= 200'000)
        return choose(ctx, Order::fifo);

    AdmissionPlan result;
    result.planned = true;
    auto& snapshot = result.snapshot;
    snapshot.capacities = {ctx.free, ctx.next};
    const auto count = std::min<std::size_t>(6, jobs.size());
    for (std::size_t i = 0; i < count; ++i) {
        const auto& job = jobs[i];
        snapshot.ids.push_back(job.id);
        snapshot.candidates.push_back({job.tokens, job.kv,
            (1.0 + static_cast<double>(job.age) / 5000.0) /
            (1.0 + static_cast<double>(job.estimate) / 128.0)});
    }
    auto& assignment = snapshot.assignment;
    assignment = plan_batches(snapshot.candidates, snapshot.capacities, anneal_);
    if (!feasible(snapshot.candidates, snapshot.capacities, assignment)) {
        assignment = plan_batches(snapshot.candidates, snapshot.capacities, false);
        result.fallback = true;
    }
    auto free = ctx.free;
    for (std::size_t i = 0; i < count; ++i)
        if (assignment[i] == 0) select(result, free, jobs[i]);
    // Only the first wave is committed. Fill residual slots in arrival order.
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        if (i < count && assignment[i] == 0) continue;
        if (!fits(jobs[i], free)) break;
        select(result, free, jobs[i]);
    }
    if (!anneal_) snapshot = {};
    return result;
}

std::unique_ptr<AdmissionPolicy> make_admission(Admission mode) {
    switch (mode) {
        case Admission::fifo: return std::make_unique<FifoPolicy>();
        case Admission::backfill: return std::make_unique<BackfillPolicy>();
        case Admission::short_first: return std::make_unique<ShortFirstPolicy>(true);
        case Admission::predicted_short: return std::make_unique<ShortFirstPolicy>(false);
        case Admission::greedy: return std::make_unique<PlannerPolicy>(false);
        case Admission::qubo: return std::make_unique<PlannerPolicy>(true);
    }
    throw std::invalid_argument("unknown admission policy");
}
} // namespace llm_sim
