#include "llm_sim/engine.hpp"
#include "llm_sim/calibrated.hpp"
#include "llm_sim/qubo.hpp"

#include <array>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

namespace {

using namespace llm_sim;
namespace fs = std::filesystem;

struct Options {
    Limits limits;
    Scheduling scheduling;
    int request_count = 120;
    std::uint32_t seed = 42;
    std::string scenario = "all";
    std::string policy = "all";
    fs::path workload;
    fs::path output;
    fs::path timing_profile;
    fs::path qubo_output;
    bool trace = false;
    bool quiet_trace = false;
};

struct Scenario {
    std::string name;
    std::vector<Request> requests;
};

void print_help() {
    std::cout
        << "LLM inference scheduler simulator\n"
        << "  --scenario all|light|burst|mixed|demo  Built-in workload (default: all)\n"
        << "  --workload PATH                       CSV: arrival_us,input_tokens,output_tokens[,max_output_tokens]\n"
        << "  --policy all|both|fcfs|static|continuous  all compares three policies; both runs FCFS and continuous\n"
        << "  --seed N                              Random seed (default: 42)\n"
        << "  --kv N                                KV capacity in tokens (default: 8192)\n"
        << "  --batch N                             Active sequence limit (default: 12)\n"
        << "  --step-tokens N                       Per-round input token budget (default: 1536)\n"
        << "  --prefill-chunk N                     Max prompt tokens per request per round (0: whole prompt)\n"
        << "  --kv-policy oracle|maximum|dynamic|predicted\n"
        << "  --admission fifo|backfill|short|predicted-short|greedy|qubo (FCFS always FIFO)\n"
        << "              short requires oracle KV, predicted-short requires non-oracle KV\n"
        << "  --adaptive prefill|batch|both           Adaptive round configuration\n"
        << "  --target-gap-us N                      Adaptive timing target (default 2000 us)\n"
        << "  --timing-profile PATH                  Calibration coefficients\n"
        << "  --count N                              Requests per random scenario\n"
        << "  --charge-planning                      Add measured planning duration to clock\n"
        << "  --dump-qubo DIR                        Alone: example. With --admission qubo: runtime matrix\n"
        << "  --out DIR                             Export summary.csv and requests.csv\n"
        << "  --trace                               Print rounds and export steps/events with --out\n"
        << "  --quiet-trace                         Export trace without printing rounds\n";
}

template <typename Integer>
Integer number(std::string_view value, std::string_view name) {
    const auto start = value.find_first_not_of(" \t\r");
    if (start == std::string_view::npos) {
        throw std::invalid_argument("missing integer for " + std::string(name));
    }
    value = value.substr(start, value.find_last_not_of(" \t\r") - start + 1);
    Integer result{};
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
    if (error != std::errc{} || end != value.data() + value.size()) {
        throw std::invalid_argument("invalid integer for " + std::string(name));
    }
    return result;
}

Options parse_options(int argc, char** argv) {
    Options options;
    bool explicit_scenario = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--trace" || flag == "--quiet-trace") {
            options.trace = true;
            options.quiet_trace = flag == "--quiet-trace";
            continue;
        }
        if (flag == "--charge-planning") {
            options.scheduling.charge_planning = true;
            continue;
        }
        if (++i == argc) {
            throw std::invalid_argument("missing value for " + std::string(flag));
        }
        const std::string_view value = argv[i];
        if (flag == "--scenario") {
            options.scenario = value;
            explicit_scenario = true;
        } else if (flag == "--workload") {
            options.workload = fs::u8path(value);
        } else if (flag == "--out") {
            options.output = fs::u8path(value);
        } else if (flag == "--dump-qubo") {
            options.qubo_output = fs::u8path(value);
        } else if (flag == "--policy") {
            options.policy = value;
        } else if (flag == "--seed") {
            options.seed = number<std::uint32_t>(value, flag);
        } else if (flag == "--kv") {
            options.limits.kv_tokens = number<TokenCount>(value, flag);
        } else if (flag == "--batch") {
            options.limits.batch_size = number<int>(value, flag);
        } else if (flag == "--step-tokens") {
            options.limits.step_tokens = number<TokenCount>(value, flag);
        } else if (flag == "--prefill-chunk") {
            options.limits.prefill_chunk_tokens = number<TokenCount>(value, flag);
        } else if (flag == "--count") {
            options.request_count = number<int>(value, flag);
        } else if (flag == "--timing-profile") {
            options.timing_profile = fs::u8path(value);
        } else if (flag == "--target-gap-us") {
            options.scheduling.target_gap_us = number<Time>(value, flag);
        } else if (flag == "--kv-policy") {
            if (value == "oracle") options.scheduling.kv = KvPolicy::oracle;
            else if (value == "maximum") options.scheduling.kv = KvPolicy::maximum;
            else if (value == "dynamic") options.scheduling.kv = KvPolicy::dynamic;
            else if (value == "predicted") options.scheduling.kv = KvPolicy::predicted;
            else throw std::invalid_argument("unknown KV policy");
        } else if (flag == "--admission") {
            if (value == "fifo") options.scheduling.admission = Admission::fifo;
            else if (value == "backfill") options.scheduling.admission = Admission::backfill;
            else if (value == "short") options.scheduling.admission = Admission::short_first;
            else if (value == "predicted-short") options.scheduling.admission = Admission::predicted_short;
            else if (value == "greedy") options.scheduling.admission = Admission::greedy;
            else if (value == "qubo") options.scheduling.admission = Admission::qubo;
            else throw std::invalid_argument("unknown admission rule");
        } else if (flag == "--adaptive") {
            options.scheduling.adaptive_batch = value == "batch" || value == "both";
            options.scheduling.adaptive_prefill = value == "prefill" || value == "both";
            if (!options.scheduling.adaptive_batch && !options.scheduling.adaptive_prefill) {
                throw std::invalid_argument("unknown adaptive mode");
            }
        } else {
            throw std::invalid_argument("unknown option " + std::string(flag));
        }
    }
    if (explicit_scenario && !options.workload.empty()) {
        throw std::invalid_argument("choose either --scenario or --workload");
    }
    if (options.request_count <= 0 || options.request_count > 100'000) {
        throw std::invalid_argument("request count must be in [1, 100000]");
    }
    if (options.policy != "all" && options.policy != "both" && options.policy != "fcfs" &&
        options.policy != "static" && options.policy != "continuous") {
        throw std::invalid_argument("unknown scheduling policy: " + options.policy);
    }
    if (!options.qubo_output.empty() && (options.scheduling.admission != Admission::qubo ||
        options.policy == "fcfs")) {
        throw std::invalid_argument("runtime QUBO export requires --admission qubo and a batch policy");
    }
    return options;
}

Scenario read_workload(const fs::path& file) {
    std::ifstream input(file);
    if (!input) {
        throw std::runtime_error("could not open workload: " + file.u8string());
    }
    Scenario scenario{"custom", {}};
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (line_number == 1 && line.compare(0, 3, "\xEF\xBB\xBF") == 0) {
            line.erase(0, 3);
        }
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.find_first_not_of(" \t") == std::string::npos ||
            line == "arrival_us,input_tokens,output_tokens" ||
            line == "arrival_us,input_tokens,output_tokens,max_output_tokens") {
            continue;
        }
        const auto first = line.find(',');
        const auto second = first == std::string::npos ? first : line.find(',', first + 1);
        const auto third = second == std::string::npos ? second : line.find(',', second + 1);
        try {
            if (second == std::string::npos ||
                (third != std::string::npos && line.find(',', third + 1) != std::string::npos)) {
                throw std::invalid_argument("expected three or four comma-separated integers");
            }
            const std::string_view view = line;
            const auto maximum = third == std::string::npos ? 0 :
                number<TokenCount>(view.substr(third + 1), "max_output_tokens");
            if (third != std::string::npos && maximum <= 0) {
                throw std::invalid_argument("max_output_tokens must be positive");
            }
            scenario.requests.push_back({
                number<Time>(view.substr(0, first), "arrival_us"),
                number<TokenCount>(view.substr(first + 1, second - first - 1), "input_tokens"),
                number<TokenCount>(view.substr(second + 1, third - second - 1), "output_tokens"),
                maximum
            });
        } catch (const std::invalid_argument& error) {
            throw std::invalid_argument("CSV line " + std::to_string(line_number) + ": " + error.what());
        }
    }
    if (input.bad() || scenario.requests.empty()) {
        throw std::runtime_error("could not read any requests from workload");
    }
    return scenario;
}

Scenario random_workload(std::string name, std::uint32_t seed, int request_count) {
    Scenario scenario{std::move(name), {}};
    std::mt19937 generator(seed);
    const auto sample = [&](int lo, int hi) {
        // Reject the uneven tail so the seeded stream is independent of the C++ library.
        constexpr std::uint64_t states = std::uint64_t{1} << 32;
        const auto width = static_cast<std::uint64_t>(hi - lo + 1);
        const auto ceiling = states - states % width;
        std::uint64_t value;
        do {
            value = generator();
        } while (value >= ceiling);
        return lo + static_cast<int>(value % width);
    };
    Time arrival = 0;
    for (int i = 0; i < request_count; ++i) {
        if (scenario.name == "light") {
            if (i > 0) {
                arrival += sample(35'000, 90'000);
            }
            scenario.requests.push_back({arrival, sample(24, 96), sample(8, 32), 256});
        } else if (scenario.name == "burst") {
            if (i > 0) {
                arrival += i % 20 == 0 ? sample(25'000, 50'000) : sample(0, 400);
            }
            scenario.requests.push_back({arrival, sample(64, 256), sample(24, 96), 256});
        } else {
            if (i > 0) {
                arrival += sample(500, 9'000);
            }
            if (sample(1, 5) == 1) {
                scenario.requests.push_back({arrival, sample(512, 1200), sample(96, 192), 256});
            } else {
                scenario.requests.push_back({arrival, sample(24, 128), sample(8, 48), 256});
            }
        }
    }
    return scenario;
}

std::vector<Scenario> scenarios(const Options& options) {
    if (!options.workload.empty()) {
        return {read_workload(options.workload)};
    }
    if (options.scenario == "demo") {
        return {{"demo", {{0, 4, 4}, {0, 2, 2}, {300, 3, 2}}}};
    }
    const std::array names{"light", "burst", "mixed"};
    std::vector<Scenario> result;
    for (const auto* name : names) {
        if (options.scenario == "all" || options.scenario == name) {
            result.push_back(random_workload(name, options.seed, options.request_count));
        }
    }
    if (result.empty()) {
        throw std::invalid_argument("unknown scenario: " + options.scenario);
    }
    return result;
}

std::string ids(const std::vector<std::size_t>& requests) {
    std::string value;
    for (const auto id : requests) {
        if (!value.empty()) {
            value += '|';
        }
        value += std::to_string(id + 1);
    }
    return value;
}

struct Reports {
    std::ofstream summary;
    std::ofstream requests;
    std::ofstream steps;
    std::ofstream diagnostics;
    std::ofstream events;
    std::ofstream lengths;
    std::ofstream rounds;
    std::ofstream gaps;

    Reports(const fs::path& directory, bool trace) {
        fs::create_directories(directory);
        if (!trace) {
            // Keep previous traces out of the current report without deleting user files.
            fs::path previous;
            for (auto name : {"steps.csv", "events.csv", "decisions.csv"}) {
                const auto path = directory / name;
                if (!fs::exists(path)) continue;
                if (!fs::is_regular_file(path) || fs::is_symlink(path))
                    throw std::runtime_error("unsafe trace destination: " + path.u8string());
                std::ifstream old(path);
                std::string header;
                std::getline(old, header);
                old.close();
                if (header.rfind("scenario,policy,", 0) != 0)
                    throw std::runtime_error("unrecognized trace file: " + path.u8string());
                if (previous.empty()) {
                    for (int n = 1; ; ++n) {
                        previous = directory / ("previous-trace-" + std::to_string(n));
                        if (fs::create_directory(previous)) break;
                    }
                }
                fs::rename(path, previous / name);
            }
        }
        open(summary, directory / "summary.csv",
             "scenario,policy,seed,kv_capacity,batch_limit,step_budget,requests,generated_tokens,"
             "makespan_us,throughput_tok_s,mean_ttft_ms,mean_tpot_ms,tpot_samples,mean_latency_ms,"
             "peak_kv_tokens,peak_reserved_tokens,prefill_chunk,p95_ttft_ms,p99_latency_ms,"
             "mean_queue_ms,mean_prefill_service_ms,mean_prefill_per_output_gap_ms,"
             "max_inter_token_gap_ms");
        open(requests, directory / "requests.csv",
             "scenario,policy,id,arrival_us,input_tokens,output_tokens,admitted_us,first_token_us,"
             "finished_us,prefill_service_us,prefill_between_tokens_us");
        open(diagnostics, directory / "diagnostics.csv",
             "scenario,policy,p99_gap_ms,mean_idle_reservation,mean_waiting,pauses,recomputed_tokens,"
             "planning_calls,planning_fallbacks,planning_us,kv_blocked_rounds,budget_blocked_rounds,batch_blocked_rounds,"
             "rounds,reduced_limit_rounds");
        open(gaps, directory / "gaps.csv",
             "scenario,policy,id,own_decode_us,other_decode_us,other_prefill_us,replay_us,planning_us");
        open(lengths, directory / "lengths.csv", "scenario,policy,id,actual,prediction,maximum");
        if (trace) {
            open(steps, directory / "steps.csv",
                 "scenario,policy,start_us,end_us,decode_ids,prefill_ids,finished_ids,kv_peak_tokens,"
                 "kv_reserved_tokens,decode_us,prefill_us,prefill_tokens");
            open(events, directory / "events.csv", "scenario,policy,time_us,id,event,tokens,kv_used,kv_reserved");
            open(rounds, directory / "decisions.csv",
                 "scenario,policy,start_us,waiting,live_limit,prefill_budget,chunk_limit,blocked_by");
        }
    }

    static void open(std::ofstream& stream, const fs::path& path, const char* header) {
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream.open(path);
        stream << std::fixed << std::setprecision(6) << header << '\n';
    }

    void close() {
        summary.close();
        requests.close();
        diagnostics.close();
        lengths.close();
        gaps.close();
        if (steps.is_open()) {
            steps.close();
            events.close();
            rounds.close();
        }
    }
};

void report(const Options& options, const Scenario& scenario, const char* policy,
            const Run& run, Reports* files) {
    const auto& m = run.metrics;
    std::cout << std::left << std::setw(9) << scenario.name << std::setw(13) << policy
              << std::right << std::setw(5) << scenario.requests.size()
              << std::setw(9) << m.generated_tokens
              << std::setw(12) << static_cast<double>(m.makespan_us) / 1000.0
              << std::setw(11) << m.throughput << std::setw(11) << m.mean_ttft_ms;
    if (m.tpot_samples == 0) {
        std::cout << std::setw(10) << "n/a";
    } else {
        std::cout << std::setw(10) << m.mean_tpot_ms;
    }
    std::cout << std::setw(13) << m.mean_latency_ms
              << std::setw(11) << m.p95_ttft_ms << std::setw(12) << m.p99_latency_ms
              << std::setw(10) << m.peak_kv_tokens << '\n';
    if (files) {
        const auto prefix = scenario.name + ',' + policy + ',';
        files->diagnostics << prefix << m.p99_gap_ms << ',' << m.mean_idle_reservation << ','
            << m.mean_waiting << ',' << m.pauses << ',' << m.recomputed_tokens << ',' << m.planning_calls
            << ',' << m.planning_fallbacks << ',' << m.planning_us << ',' << m.kv_blocked_rounds
            << ',' << m.budget_blocked_rounds << ',' << m.batch_blocked_rounds
            << ',' << m.rounds << ',' << m.reduced_limit_rounds << '\n';
        for (const auto& event : run.events) {
            files->events << prefix << event.time_us << ',' << event.request_id+1 << ',' << event.type
                << ',' << event.tokens << ',' << event.used << ',' << event.reserved << '\n';
        }
        auto& summary = files->summary;
        summary << prefix;
        if (scenario.name != "custom" && scenario.name != "demo") {
            summary << options.seed;
        }
        summary << ',' << options.limits.kv_tokens << ','
                << (std::string_view(policy) == "fcfs" ? 1 : options.limits.batch_size) << ','
                << options.limits.step_tokens << ',' << scenario.requests.size() << ','
                << m.generated_tokens << ',' << m.makespan_us << ',' << m.throughput << ','
                << m.mean_ttft_ms << ',';
        if (m.tpot_samples > 0) {
            summary << m.mean_tpot_ms;
        }
        summary << ',' << m.tpot_samples << ',' << m.mean_latency_ms << ',' << m.peak_kv_tokens
                << ',' << m.peak_reserved_tokens << ',' << options.limits.prefill_chunk_tokens
                << ',' << m.p95_ttft_ms << ',' << m.p99_latency_ms << ',' << m.mean_queue_ms
                << ',' << m.mean_prefill_service_ms << ',';
        if (m.tpot_samples > 0) {
            summary << m.mean_prefill_per_output_gap_ms;
        }
        summary << ',';
        if (m.tpot_samples > 0) {
            summary << static_cast<double>(m.max_inter_token_gap_us) / 1000.0;
        }
        summary << '\n';
        for (std::size_t i = 0; i < scenario.requests.size(); ++i) {
            const auto& input = scenario.requests[i];
            const auto& sample = run.requests[i];
            files->gaps << prefix << i+1 << ',' << sample.own_decode_us << ',' << sample.other_decode_us
                        << ',' << sample.prefill_between_tokens_us << ',' << sample.replay_us
                        << ',' << sample.planning_between_tokens_us << '\n';
            files->lengths << prefix << i+1 << ',' << sample.output_tokens << ',' << sample.predicted_output
                << ',' << (input.max_output_tokens ? input.max_output_tokens : input.output_tokens) << '\n';
            files->requests << prefix << i + 1 << ',' << input.arrival_us << ','
                            << input.input_tokens << ',' << input.output_tokens << ','
                            << sample.admitted_us << ',' << sample.first_token_us << ','
                            << sample.finished_us << ',' << sample.prefill_service_us << ','
                            << sample.prefill_between_tokens_us << '\n';
        }
    }
    for (const auto& step : run.steps) {
        const auto decode = ids(step.decode);
        const auto prefill = ids(step.prefill);
        const auto finished = ids(step.finished);
        if (!options.quiet_trace) std::cout << "  " << step.start_us << ".." << step.end_us << " us"
                  << "  decode=[" << decode << "]  prefill=[" << prefill << "]"
                  << "  done=[" << finished << "]  kv=" << step.kv_peak_tokens << '/'
                  << step.kv_reserved_tokens << "  prefill_tokens=" << step.prefill_tokens << '\n';
        if (files && files->steps.is_open()) {
            files->steps << scenario.name << ',' << policy << ',' << step.start_us << ','
                         << step.end_us << ',' << decode << ',' << prefill << ',' << finished
                         << ',' << step.kv_peak_tokens << ',' << step.kv_reserved_tokens
                         << ',' << step.decode_us << ',' << step.prefill_us << ',' << step.prefill_tokens << '\n';
            files->rounds << scenario.name << ',' << policy << ',' << step.start_us << ','
                          << step.waiting_before_admission << ',' << step.live_limit << ','
                          << step.prefill_budget << ',' << step.chunk_limit << ',' << step.blocked_by << '\n';
        }
    }
}

void export_matrix(const fs::path& folder, const QuboSnapshot& snapshot) {
    fs::create_directories(folder);
    std::ofstream matrix(folder / "matrix.csv"), variables(folder / "variables.csv"),
                  problem(folder / "problem.csv");
    for (auto stream : {&matrix, &variables, &problem})
        stream->exceptions(std::ios::badbit | std::ios::failbit);
    write_qubo(matrix, variables, problem, snapshot);
    matrix.close();
    variables.close();
    problem.close();
}

}  // namespace

int run_cli(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            print_help();
            return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "--dump-qubo") {
            const auto folder = fs::u8path(argv[2]);
            fs::create_directories(folder);
            std::ofstream validation(folder / "solver.csv"), definition(folder / "model.txt");
            validation.exceptions(std::ios::badbit | std::ios::failbit);
            definition.exceptions(std::ios::badbit | std::ios::failbit);
            QuboSnapshot example{0, {0,1,2}, {{3,4,5}, {2,2,4}, {2,3,4}}, {{{2,4,5}, {2,4,5}}}, {}};
            example.assignment = plan_batches(example.candidates, example.capacities, true);
            export_matrix(folder, example);
            write_solver_validation(validation);
            write_offline_qubo(folder);
            definition << "E = 1260 + sum_{i<=j} Q_ij * z_i * z_j\n"
                       << "The capacities of both batches are 2 requests, 4 input tokens and 5 KV slots.\n"
                       << "Candidates (round tokens, KV slots, reward): (3,4,5), (2,2,4), (2,3,4).\n"
                       << "Batch 1 receives half the reward of batch 0. The constraint penalty is 14.\n"
                       << "Exact optimum energy is -10.5: candidates 2 and 3 go first, candidate 1 goes second.\n";
            validation.close();
            definition.close();
            return 0;
        }
        const auto options = parse_options(argc, argv);
        const auto inputs = scenarios(options);
        std::unique_ptr<ExecutionBackend> backend;
        if (options.timing_profile.empty()) backend = std::make_unique<SimulatedBackend>();
        else backend = std::make_unique<CalibratedBackend>(options.timing_profile);
        std::vector<Engine> engines;
        engines.reserve(inputs.size());
        for (const auto& scenario : inputs) {
            auto& engine = engines.emplace_back(options.limits, *backend, options.scheduling);
            for (std::size_t i = 0; i < scenario.requests.size(); ++i) {
                try {
                    if (options.scheduling.admission == Admission::predicted_short &&
                        options.policy != "fcfs" && !scenario.requests[i].max_output_tokens)
                        throw std::invalid_argument("predicted-short requires an independent output maximum");
                    engine.submit(scenario.requests[i]);
                } catch (const std::invalid_argument& error) {
                    throw std::invalid_argument(scenario.name + " request " + std::to_string(i + 1)
                                                + ": " + error.what());
                }
            }
        }
        std::optional<Reports> reports;
        if (!options.output.empty()) {
            reports.emplace(options.output, options.trace);
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "KV capacity=" << options.limits.kv_tokens
                  << " tokens, batch limit=" << options.limits.batch_size
                  << ", step budget=" << options.limits.step_tokens
                  << ", prefill chunk=" << options.limits.prefill_chunk_tokens << " tokens\n\n"
                  << "scenario policy         req   tokens     span_ms      tok/s    TTFT_ms"
                  << "   TPOT_ms   latency_ms   p95_TTFT     p99_lat   peak_KV\n";
        bool exported = false;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            for (const auto& [policy, name] : {std::pair{Policy::fcfs, "fcfs"},
                                              std::pair{Policy::static_batch, "static"},
                                              std::pair{Policy::continuous, "continuous"}}) {
                if (options.policy == "all" || options.policy == name ||
                    (options.policy == "both" && policy != Policy::static_batch)) {
                    QuboSnapshot snapshot;
                    auto run = engines[i].run(policy, options.trace, options.qubo_output.empty() ? nullptr : &snapshot);
                    if (!snapshot.candidates.empty()) {
                        export_matrix(options.qubo_output / (inputs[i].name + "-" + name), snapshot);
                        exported = true;
                    }
                    report(options, inputs[i], name, run, reports ? &*reports : nullptr);
                }
            }
        }
        if (reports) {
            reports->close();
        }
        if (!options.qubo_output.empty() && !exported)
            throw std::runtime_error("no QUBO planning round was reached");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

int main(int argc, char** argv) {
#ifdef _WIN32
    try {
        int count = 0;
        const std::unique_ptr<wchar_t*, decltype(&LocalFree)> wide(
            CommandLineToArgvW(GetCommandLineW(), &count), &LocalFree);
        if (!wide) throw std::runtime_error("could not read Unicode command line");
        std::vector<std::string> utf8;
        utf8.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const auto* arg = wide.get()[i];
            const auto size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, arg, -1, nullptr, 0, nullptr, nullptr);
            if (size <= 0) throw std::runtime_error("invalid Unicode command argument");
            std::string buffer(static_cast<std::size_t>(size), '\0');
            if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, arg, -1, buffer.data(), size, nullptr, nullptr)) {
                throw std::runtime_error("could not encode command argument");
            }
            buffer.pop_back();
            utf8.push_back(std::move(buffer));
        }
        std::vector<char*> arguments;
        arguments.reserve(utf8.size() + 1);
        for (auto& arg : utf8) arguments.push_back(arg.data());
        arguments.push_back(nullptr);
        argc = count;
        argv = arguments.data();
        return run_cli(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
#else
    return run_cli(argc, argv);
#endif
}
