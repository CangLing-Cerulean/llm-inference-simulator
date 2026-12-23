#pragma once

#include "llm_sim/engine.hpp"
#include <stdexcept>

namespace llm_sim {

class KVCacheManager {
    struct Allocation { TokenCount used = 0, reserved = 0; };
    std::vector<Allocation> entries_;
    TokenCount capacity_, used_ = 0, reserved_ = 0;

public:
    KVCacheManager(TokenCount capacity, std::size_t requests)
        : entries_(requests), capacity_(capacity) {
        if (capacity <= 0) throw std::invalid_argument("invalid KV capacity");
    }

    TokenCount used() const { return used_; }
    TokenCount reserved() const { return reserved_; }
    TokenCount available() const { return capacity_ - reserved_; }
    bool full(std::size_t id) const {
        const auto& entry = entries_.at(id);
        return entry.used == entry.reserved;
    }
    void reserve(std::size_t id, TokenCount count) {
        auto& entry = entries_.at(id);
        if (count <= 0 || count > available()) throw std::logic_error("invalid KV reservation");
        entry.reserved += count;
        reserved_ += count;
    }
    void append(std::size_t id, TokenCount count) {
        auto& entry = entries_.at(id);
        if (count <= 0 || count > entry.reserved - entry.used)
            throw std::logic_error("KV append exceeds request reservation");
        entry.used += count;
        used_ += count;
    }
    void release(std::size_t id) {
        auto& entry = entries_.at(id);
        if (!entry.reserved) throw std::logic_error("KV already released");
        used_ -= entry.used;
        reserved_ -= entry.reserved;
        entry = {};
    }
};
} // namespace llm_sim
