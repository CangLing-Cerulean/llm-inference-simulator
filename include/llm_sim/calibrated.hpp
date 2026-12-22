#pragma once

#include "llm_sim/engine.hpp"
#include <array>
#include <filesystem>

namespace llm_sim {

using TimingFeatures = std::array<double, 6>;
TimingFeatures timing_features(const std::vector<WorkItem>& items);

class CalibratedBackend final : public ExecutionBackend {
public:
    explicit CalibratedBackend(const std::filesystem::path& coefficients);
    StepTiming execute(const Batch& batch) override;

private:
    TimingFeatures decode_{};
    TimingFeatures prefill_{};
};

}  // namespace llm_sim
