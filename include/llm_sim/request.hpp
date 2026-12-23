#pragma once

#include "llm_sim/engine.hpp"
#include <algorithm>
#include <stdexcept>

namespace llm_sim {

// One object per request per run. Logical progress survives physical eviction.
class RequestState {
    enum class Phase { waiting, running, paused, finished };
    Phase phase_ = Phase::waiting;
    TokenCount input_, generated_ = 0, cached_ = 0, replay_ = 0;
    Time arrival_, paused_at_ = 0, last_token_ = 0;
    Time first_prefill_ = 0, first_planning_ = 0;

public:
    explicit RequestState(const Request& request)
        : input_(request.input_tokens), arrival_(request.arrival_us) {}

    bool paused() const { return phase_ == Phase::paused; }
    bool finished() const { return phase_ == Phase::finished; }
    TokenCount generated() const { return generated_; }
    TokenCount cached() const { return cached_; }
    TokenCount remaining() const {
        return input_ + std::max<TokenCount>(0, generated_ - 1) - cached_;
    }
    bool ready() const { return phase_ == Phase::running && generated_ > 0 && !remaining(); }
    Time firstPrefill() const { return first_prefill_; }
    Time firstPlanning() const { return first_planning_; }

    void admit(Time now) {
        if (phase_ != Phase::waiting || now < arrival_) throw std::logic_error("invalid admission");
        phase_ = Phase::running;
    }
    void pause(Time now) {
        if (phase_ != Phase::running) throw std::logic_error("cannot pause");
        phase_ = Phase::paused;
        paused_at_ = now;
        replay_ = cached_;
        cached_ = 0;
    }
    Time resume(Time now) {
        if (!paused() || now < paused_at_) throw std::logic_error("cannot resume");
        phase_ = Phase::running;
        return now - paused_at_;
    }
    TokenCount prefill(TokenCount count, Time now, Time prefill_clock, Time planning_clock) {
        if (phase_ != Phase::running || count <= 0 || count > remaining())
            throw std::logic_error("invalid prefill");
        const auto replayed = std::clamp(replay_ - cached_, TokenCount{0}, count);
        cached_ += count;
        if (!remaining() && !generated_) {
            generated_ = 1;
            first_prefill_ = prefill_clock;
            first_planning_ = planning_clock;
            last_token_ = now;
        }
        return replayed;
    }
    Time decode(Time now) {
        if (!ready() || now <= last_token_) throw std::logic_error("invalid decode");
        const auto gap = now - last_token_;
        last_token_ = now;
        ++cached_;
        ++generated_;
        return gap;
    }
    void finish() {
        if (!ready()) throw std::logic_error("invalid completion");
        phase_ = Phase::finished;
        cached_ = 0;
    }
};

} // namespace llm_sim
