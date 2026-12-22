#include "llm_sim/qubo.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>

namespace llm_sim {
namespace {

Resources cost(const Candidate& item) {
    return {1, item.tokens, item.kv};
}

bool fits(const Resources& available, const Resources& need) {
    return available[0] >= need[0] && available[1] >= need[1] && available[2] >= need[2];
}

Assignment greedy(const std::vector<Candidate>& candidates, std::array<Resources, 2> available) {
    Assignment result(candidates.size(), -1);
    for (int batch = 0; batch < 2; ++batch) {
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            const auto need = cost(candidates[i]);
            if (result[i] == -1 && fits(available[batch], need)) {
                result[i] = batch;
                for (std::size_t r = 0; r < need.size(); ++r) {
                    available[batch][r] -= need[r];
                }
            }
        }
    }
    return result;
}

// Eliminate slack bits exactly: for each resource use max(0, capacity - demand).
// One categorical variable per item enforces the binary uniqueness constraint.
double energy(const std::vector<Candidate>& candidates,
              const std::array<Resources, 2>& capacities, const Assignment& assignment,
              double penalty) {
    auto available = capacities;
    double value = objective(candidates, assignment);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (assignment[i] < 0) continue;
        const auto need = cost(candidates[i]);
        for (std::size_t r = 0; r < need.size(); ++r) {
            available[assignment[i]][r] -= need[r];
        }
    }
    for (const auto& batch : available) {
        for (auto left : batch) {
            if (left < 0) value += penalty * static_cast<double>(left) * static_cast<double>(left);
        }
    }
    return value;
}

}  // namespace

double objective(const std::vector<Candidate>& candidates, const Assignment& assignment) {
    double value = 0;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (assignment[i] >= 0) {
            value -= candidates[i].reward * (assignment[i] == 0 ? 1.0 : 0.5);
        }
    }
    return value;
}

bool feasible(const std::vector<Candidate>& candidates,
              const std::array<Resources, 2>& capacities, const Assignment& assignment) {
    if (candidates.size() != assignment.size()) return false;
    auto available = capacities;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto batch = assignment[i];
        if (batch == -1) continue;
        if (batch < 0 || batch > 1) return false;
        const auto need = cost(candidates[i]);
        if (!fits(available[batch], need)) return false;
        for (std::size_t r = 0; r < need.size(); ++r) available[batch][r] -= need[r];
    }
    return true;
}

Assignment plan_batches(const std::vector<Candidate>& candidates,
                        const std::array<Resources, 2>& capacities, bool anneal) {
    auto best = greedy(candidates, capacities);
    if (!anneal || candidates.empty()) return best;
    auto current = best;
    double best_energy = objective(candidates, best);
    double current_energy = best_energy;
    double scale = 1;
    for (const auto& item : candidates) scale += item.reward;
    std::mt19937 rng(42);
    std::uniform_int_distribution<std::size_t> item(0, candidates.size() - 1);
    std::uniform_real_distribution<double> uniform(0, 1);
    constexpr int iterations = 240;
    for (int i = 0; i < iterations; ++i) {
        const auto index = item(rng);
        const auto previous = current[index];
        current[index] = ((previous + 1 + 1 + static_cast<int>(rng() % 2)) % 3) - 1;
        const auto proposed = energy(candidates, capacities, current, scale);
        const auto frac = 1.0 - static_cast<double>(i) / iterations;
        const auto temperature = scale * (0.6 * frac * frac + 0.002);
        if (proposed <= current_energy || uniform(rng) < std::exp((current_energy - proposed) / temperature)) {
            current_energy = proposed;
            if (proposed < best_energy && feasible(candidates, capacities, current)) {
                best = current;
                best_energy = proposed;
            }
        } else {
            current[index] = previous;
        }
    }
    return best;
}

Assignment exact_batches(const std::vector<Candidate>& candidates,
                         const std::array<Resources, 2>& capacities) {
    if (candidates.size() > 10) throw std::invalid_argument("exact solver supports at most 10 candidates");
    Assignment best(candidates.size(), -1);
    auto current = best;
    const auto enumerate = [&](const auto& self, std::size_t i) -> void {
        if (i == current.size()) {
            if (feasible(candidates, capacities, current) &&
                objective(candidates, current) < objective(candidates, best)) best = current;
            return;
        }
        for (int bin = -1; bin < 2; ++bin) {
            current[i] = bin;
            self(self, i + 1);
        }
    };
    enumerate(enumerate, 0);
    return best;
}

void write_qubo(std::ostream& matrix, std::ostream& variables, std::ostream& problem,
                const QuboSnapshot& snapshot) {
    const auto& candidates = snapshot.candidates;
    const auto& capacities = snapshot.capacities;
    double penalty = 1;
    for (const auto& item : candidates) penalty += item.reward;
    double constant = 0;
    for (const auto& batch : capacities) {
        for (auto cap : batch) constant += penalty * static_cast<double>(cap) * static_cast<double>(cap);
    }
    matrix << std::setprecision(17);
    problem << std::setprecision(17)
            << "time_us,index,id,tokens,kv,reward,assignment,slots0,tokens0,kv0,slots1,tokens1,kv1,penalty,constant,energy\n";
    const auto selected_energy = energy(candidates, capacities, snapshot.assignment, penalty);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        problem << snapshot.time_us << ',' << i << ',' << snapshot.ids.at(i)+1 << ','
                << candidates[i].tokens << ',' << candidates[i].kv << ',' << candidates[i].reward
                << ',' << snapshot.assignment.at(i);
        for (const auto& batch : capacities) {
            for (auto cap : batch) problem << ',' << cap;
        }
        problem << ',' << penalty << ',' << constant << ',' << selected_energy << '\n';
    }
    std::vector<std::string> names;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        for (int b = 0; b < 2; ++b) names.push_back("x" + std::to_string(i) + "_b" + std::to_string(b));
    }
    const auto x_count = names.size();
    std::vector<std::vector<double>> q(x_count, std::vector<double>(x_count));
    const auto square = [&](std::size_t b, std::size_t r) {
        std::vector<double> coefficients(names.size());
        for (std::size_t i = 0; i < candidates.size(); ++i) coefficients[2 * i + b] = static_cast<double>(cost(candidates[i])[r]);
        const auto cap = capacities[b][r];
        auto remaining = cap;
        for (TokenCount place = 1; remaining > 0;) {
            const auto weight = std::min(place, remaining);
            names.push_back("slack_b" + std::to_string(b) + "_r" + std::to_string(r) + "_w" + std::to_string(weight) + "_v" + std::to_string(names.size()));
            coefficients.push_back(static_cast<double>(weight));
            remaining -= weight;
            if (remaining > 0) place = std::min(remaining, place + std::min(place, remaining));
        }
        q.resize(names.size());
        for (auto& row : q) row.resize(names.size());
        for (std::size_t i = 0; i < names.size(); ++i) {
            const auto c = coefficients[i];
            q[i][i] += penalty * c * (c - 2 * static_cast<double>(cap));
            for (std::size_t j = i + 1; j < names.size(); ++j) q[i][j] += 2 * penalty * c * coefficients[j];
        }
    };
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t r = 0; r < 3; ++r) square(b, r);
    }
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        q[2*i][2*i] -= candidates[i].reward;
        q[2*i+1][2*i+1] -= candidates[i].reward * 0.5;
        q[2*i][2*i+1] += penalty;
    }
    variables << "index,variable\n";
    matrix << "i,j,q\n";
    for (std::size_t i = 0; i < q.size(); ++i) {
        variables << i << ',' << names[i] << '\n';
        for (std::size_t j = i; j < q.size(); ++j) {
            if (q[i][j] != 0) matrix << i << ',' << j << ',' << q[i][j] << '\n';
        }
    }
}

void write_solver_validation(std::ostream& report) {
    report << "case,candidates,greedy,annealing,exact,feasible,optimal,gap\n";
    std::mt19937 rng(991);
    for (int scenario = 0; scenario < 40; ++scenario) {
        const auto count = 3u + rng() % 4u;
        std::vector<Candidate> candidates;
        for (std::size_t i = 0; i < count; ++i) {
            auto tokens = TokenCount{1} + static_cast<TokenCount>(rng() % 6);
            candidates.push_back({tokens, tokens + static_cast<TokenCount>(rng() % 5),
                                  1.0 + static_cast<double>(rng() % 8)});
        }
        const std::array<Resources, 2> capacities{{{2, 7, 10}, {3, 10, 14}}};
        const auto greedy_value = objective(candidates, plan_batches(candidates, capacities, false));
        const auto best = plan_batches(candidates, capacities, true);
        const auto annealing_value = objective(candidates, best);
        const auto exact_value = objective(candidates, exact_batches(candidates, capacities));
        const auto legal = feasible(candidates, capacities, best);
        if (!legal || annealing_value < exact_value || annealing_value > greedy_value) {
            throw std::logic_error("QUBO failed small-instance validation");
        }
        report << scenario + 1 << ',' << count << ',' << greedy_value << ',' << annealing_value << ','
               << exact_value << ',' << legal << ',' << (annealing_value == exact_value) << ','
               << annealing_value - exact_value << '\n';
    }
}

}  // namespace llm_sim
