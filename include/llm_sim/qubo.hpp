#pragma once

#include "llm_sim/engine.hpp"
#include <array>
#include <iosfwd>
#include <filesystem>

namespace llm_sim {

struct Candidate {
    TokenCount tokens;
    TokenCount kv;
    double reward;
};

using Resources = std::array<TokenCount, 3>;  // slots, round tokens, KV slots
using Assignment = std::vector<int>;        // -1 defers, 0 and 1 select a batch

struct QuboSnapshot {
    Time time_us = 0;
    std::vector<std::size_t> ids;
    std::vector<Candidate> candidates;
    std::array<Resources, 2> capacities{};
    Assignment assignment;
};

bool feasible(const std::vector<Candidate>& candidates,
              const std::array<Resources, 2>& capacities, const Assignment& assignment);
double objective(const std::vector<Candidate>& candidates, const Assignment& assignment);
Assignment plan_batches(const std::vector<Candidate>& candidates,
                        const std::array<Resources, 2>& capacities, bool anneal);
Assignment exact_batches(const std::vector<Candidate>& candidates,
                         const std::array<Resources, 2>& capacities);
void write_qubo(std::ostream& matrix, std::ostream& variables, std::ostream& problem,
                const QuboSnapshot& snapshot);
void write_solver_validation(std::ostream& report);
void write_offline_qubo(const std::filesystem::path& directory);

}  // namespace llm_sim
