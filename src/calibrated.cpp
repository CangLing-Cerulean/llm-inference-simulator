#include "llm_sim/calibrated.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace llm_sim {

TimingFeatures timing_features(const std::vector<WorkItem>& items) {
    double input = 0, context = 0, attention = 0, longest = 0;
    for (const auto& item : items) {
        const auto n = static_cast<double>(item.input_tokens);
        const auto past = static_cast<double>(item.context_tokens);
        input += n;
        context += past;
        attention += n * (past + (n + 1) / 2);
        longest = std::max(longest, past + n);
    }
    return {1, static_cast<double>(items.size()), input, context, attention, longest};
}

CalibratedBackend::CalibratedBackend(const std::filesystem::path& coefficients) {
    std::ifstream in(coefficients);
    auto read = [&](const std::string& phase, TimingFeatures& values) {
        std::string label;
        if (!(in >> label) || label != phase) throw std::invalid_argument("invalid timing profile phase");
        for (auto& coefficient : values) {
            if (!(in >> coefficient) || !std::isfinite(coefficient) || coefficient < 0) {
                throw std::invalid_argument("invalid timing profile coefficient");
            }
        }
    };
    read("decode", decode_);
    read("prefill", prefill_);
    std::string extra;
    if (in >> extra) throw std::invalid_argument("unexpected input after timing profile");
}

StepTiming CalibratedBackend::execute(const Batch& batch) {
    const auto estimate = [](const std::vector<WorkItem>& items, const TimingFeatures& model) -> Time {
        if (items.empty()) return 0;
        const auto features = timing_features(items);
        const auto value = std::inner_product(model.begin(), model.end(), features.begin(), 0.0);
        if (!std::isfinite(value) || value >= static_cast<double>(std::numeric_limits<Time>::max())) {
            throw std::overflow_error("timing estimate out of range");
        }
        return std::max<Time>(1, static_cast<Time>(std::llround(value)));
    };
    return {estimate(batch.decode, decode_), estimate(batch.prefill, prefill_)};
}

}  // namespace llm_sim
