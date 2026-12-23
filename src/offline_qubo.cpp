#include "llm_sim/qubo.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace llm_sim {
namespace {
// Two-wave subset encoding from Mu-yin's four-job experiment. Evaluate each
// wave with the shared V4 engine, including first-token and KV semantics.
struct Option {
    int mask, size;
    Time span, total;
};

struct Matrix {
    std::vector<std::vector<Time>> q;
    Time offset = 0;
    Time minimum = std::numeric_limits<Time>::max();
    unsigned solution = 0;

    void exactlyOne(const std::vector<std::size_t>& group, Time penalty) {
        offset += penalty;
        for (auto i : group) {
            q[i][i] -= penalty;
            for (auto j : group) if (i < j) q[i][j] += 2 * penalty;
        }
    }
    void search(std::size_t i, unsigned bits, Time value) {
        if (i == q.size()) {
            if (value < minimum) {
                minimum = value;
                solution = bits;
            }
            return;
        }
        search(i + 1, bits, value);
        value += q[i][i];
        for (std::size_t j = 0; j < i; ++j) if (bits & (1u << j)) value += q[j][i];
        search(i + 1, bits | (1u << i), value);
    }
};
} // namespace

void write_offline_qubo(const std::filesystem::path& directory) {
    const Request jobs[] = {{0,24,28}, {0,32,6}, {0,8,16}, {0,12,4}};
    SimulatedBackend backend;
    std::vector<Option> choices;
    for (int mask = 1; mask < 15; ++mask) {
        Engine engine({90, 3, 55}, backend);
        int count = 0;
        TokenCount work = 0, kv = 0;
        for (int j = 0; j < 4; ++j) {
            if (!(mask & (1 << j))) continue;
            ++count;
            work += jobs[j].input_tokens;
            kv += jobs[j].input_tokens + jobs[j].output_tokens - 1;
            engine.submit(jobs[j]);
        }
        if (count > 3 || work > 55 || kv > 90) continue;
        const auto run = engine.run(Policy::static_batch);
        Time sum = 0;
        for (const auto& r : run.requests) sum += r.finished_us;
        choices.push_back({mask, count, run.metrics.makespan_us, sum});
    }
    const auto n = choices.size();
    if (n > 12) throw std::logic_error("offline example too large for exhaustive search");
    Matrix model{std::vector<std::vector<Time>>(2*n, std::vector<Time>(2*n))};
    // A single violation costs more than any feasible total completion time.
    Time longest = 0;
    for (const auto& c : choices) longest = std::max(longest, c.span);
    const auto penalty = 8 * longest + 1;
    std::ofstream vars(directory / "offline_variables.csv"), matrix(directory / "offline_matrix.csv"),
        plans(directory / "offline_plans.csv");
    for (auto file : {&vars, &matrix, &plans}) file->exceptions(std::ios::failbit | std::ios::badbit);
    vars << "index,wave,mask,span_us,total_us,offset_us\n";
    std::array<std::vector<std::size_t>, 6> groups;
    for (std::size_t i = 0; i < 2*n; ++i) {
        const auto& job = choices[i % n];
        groups[i/n].push_back(i);
        for (unsigned j = 0; j < 4; ++j) if (job.mask & (1 << j)) groups[2+j].push_back(i);
        model.q[i][i] += job.total;
        if (i < n) for (std::size_t j = 0; j < n; ++j)
            model.q[i][n+j] += job.span * choices[j].size;
        vars << i << ',' << i/n << ',' << job.mask << ',' << job.span << ',' << job.total << ',' << 6*penalty << '\n';
    }
    for (const auto& group : groups) model.exactlyOne(group, penalty);
    for (const auto& row : model.q) {
        for (std::size_t j = 0; j < row.size(); ++j) matrix << (j ? "," : "") << row[j];
        matrix << '\n';
    }
    model.search(0, 0, model.offset);
    plans.precision(12);
    plans << "first_mask,second_mask,mean_us,selected\n";
    Time best = std::numeric_limits<Time>::max();
    bool matched = false;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const auto& a = choices[i];
            const auto& b = choices[j];
            if ((a.mask ^ b.mask) != 15) continue;
            const auto total = a.total + b.total + a.span * b.size;
            best = std::min(best, total);
            const bool selected = model.solution == ((1u << i) | (1u << (n+j)));
            if (selected && total == model.minimum) matched = true;
            plans << a.mask << ',' << b.mask << ',' << static_cast<double>(total)/4 << ',' << selected << '\n';
        }
    }
    if (!matched || best != model.minimum) throw std::logic_error("offline QUBO validation failed");
    vars.close();
    matrix.close();
    plans.close();
}
} // namespace llm_sim
