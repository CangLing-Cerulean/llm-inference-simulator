#pragma once

#include "llm_sim/qubo.hpp"
#include <algorithm>
#include <memory>

namespace llm_sim {

class BatchingPolicy {
public:
    virtual ~BatchingPolicy() = default;
    virtual bool allowRefill() const = 0;
    virtual int slots(int capacity) const { return capacity; }
    virtual bool strictOrder() const { return false; }
};

class FcfsPolicy final : public BatchingPolicy {
public:
    bool allowRefill() const override { return false; }
    int slots(int) const override { return 1; }
    bool strictOrder() const override { return true; }
};

class StaticPolicy final : public BatchingPolicy {
public:
    bool allowRefill() const override { return false; }
};

class ContinuousPolicy final : public BatchingPolicy {
public:
    bool allowRefill() const override { return true; }
};

// No Request reference: the online scheduler cannot inspect a future stop event.
struct CandidateView {
    std::size_t id;
    TokenCount tokens, kv, estimate;
    Time age;
    bool splittable, resuming;
    TokenCount rank_length;
};

struct SchedulingContext {
    std::vector<CandidateView> candidates;
    Resources free, next;
    bool oracle;
};

struct AdmissionPlan {
    std::vector<std::size_t> selected_ids;
    bool planned = false;
    bool fallback = false;
    QuboSnapshot snapshot;
};

class AdmissionPolicy {
public:
    virtual ~AdmissionPolicy() = default;
    virtual AdmissionPlan plan(const SchedulingContext& context) const = 0;
    virtual std::size_t window(std::size_t waiting, std::size_t) const { return waiting; }
};

class FifoPolicy final : public AdmissionPolicy {
public:
    AdmissionPlan plan(const SchedulingContext&) const override;
    std::size_t window(std::size_t waiting, std::size_t slots) const override {
        return std::min(waiting, slots);
    }
};

class BackfillPolicy final : public AdmissionPolicy {
public:
    AdmissionPlan plan(const SchedulingContext&) const override;
};

class ShortFirstPolicy final : public AdmissionPolicy {
public:
    explicit ShortFirstPolicy(bool oracle) : oracle_(oracle) {}
    AdmissionPlan plan(const SchedulingContext&) const override;
private:
    bool oracle_;
};

class PlannerPolicy final : public AdmissionPolicy {
public:
    explicit PlannerPolicy(bool anneal) : anneal_(anneal) {}
    AdmissionPlan plan(const SchedulingContext&) const override;
    std::size_t window(std::size_t waiting, std::size_t slots) const override {
        return std::min(waiting, std::max<std::size_t>(6, slots));
    }
private:
    bool anneal_;
};

std::unique_ptr<AdmissionPolicy> make_admission(Admission mode);

} // namespace llm_sim
