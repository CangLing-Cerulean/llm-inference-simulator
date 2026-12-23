#include "llm_sim/calibrated.hpp"
#include "llm_sim/engine.hpp"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace llm_sim;
using Clock = std::chrono::steady_clock;
constexpr int slots = 4;
constexpr int capacity = 8192;
constexpr int round_tokens = 4096;

struct Probe {
    std::size_t id;
    std::size_t position;
    std::vector<llama_token> reference;
    bool rotate = false;
    bool split_prefill = false;
    bool split_decode = false;
    int slot = -1;
    int top = -1, second = -1;
    float first_logit = 0, second_logit = 0;
    int rows = 0;
    bool past_eos = false;
};

struct BatchBuffer {
    llama_batch batch = llama_batch_init(round_tokens, 0, 1);
    ~BatchBuffer() { llama_batch_free(batch); }
};

class NativeBackend final : public ExecutionBackend {
public:
    explicit NativeBackend(const char* file, const char* gpu) {
        ggml_backend_load_all();
        llama_backend_init();
        auto device = ggml_backend_dev_by_name(gpu);
        if (!device) throw std::runtime_error("GPU backend not found");
        ggml_backend_dev_t devices[] = {device, nullptr};
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.n_gpu_layers = 99;
        model_.reset(llama_model_load_from_file(file, mp));
        if (!model_) throw std::runtime_error("cannot load GGUF");
        auto cp = llama_context_default_params();
        cp.n_ctx = capacity;
        cp.n_batch = round_tokens;
        cp.n_ubatch = 512;
        cp.n_seq_max = slots;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.kv_unified = true;
        cp.no_perf = true;
        context_.reset(llama_init_from_model(model_.get(), cp));
        if (!context_) throw std::runtime_error("cannot create model context");
    }

    std::vector<llama_token> tokenize(const std::string& prompt) const {
        const auto* vocab = llama_model_get_vocab(model_.get());
        std::vector<llama_token> ids(prompt.size() + 8);
        const auto n = llama_tokenize(vocab, prompt.data(), static_cast<int>(prompt.size()),
                                      ids.data(), static_cast<int>(ids.size()), true, true);
        if (n <= 0) throw std::runtime_error("tokenization failed");
        ids.resize(static_cast<std::size_t>(n));
        return ids;
    }

    void set_prompts(std::vector<std::vector<llama_token>> prompts, bool fixed) {
        prompts_ = std::move(prompts);
        fixed_ = fixed;
        reset();
    }

    void reset() override {
        started_ = Clock::now();
        llama_memory_clear(llama_get_memory(context_.get()), false);
        generated.assign(prompts_.size(), {});
        emissions.assign(prompts_.size(), {});
        assigned_.assign(prompts_.size(), -1);
        lengths_.assign(prompts_.size(), 0);
        owners_.assign(slots, -1);
    }

    void release(std::size_t id) override {
        if (assigned_.at(id) < 0) return;
        const auto slot = assigned_[id];
        if (!llama_memory_seq_rm(llama_get_memory(context_.get()), slot, -1, -1)) {
            throw std::runtime_error("could not release sequence KV");
        }
        owners_[static_cast<std::size_t>(slot)] = -1;
        assigned_[id] = -1;
        lengths_[id] = 0;
    }

    bool stopped(std::size_t id) const override {
        return !fixed_ && llama_vocab_is_eog(llama_model_get_vocab(model_.get()), generated.at(id).back());
    }

    StepTiming execute(const Batch& batch) override {
        return {dispatch(batch.decode, probe && probe->split_decode),
                dispatch(batch.prefill, probe && probe->split_prefill)};
    }

    std::string text(std::size_t id) const {
        const auto* vocab = llama_model_get_vocab(model_.get());
        std::string result;
        for (const auto token : generated.at(id)) {
            char bytes[256];
            const auto n = llama_token_to_piece(vocab, token, bytes, sizeof(bytes), 0, false);
            if (n < 0) throw std::runtime_error("token text exceeds buffer");
            result.append(bytes, static_cast<std::size_t>(n));
        }
        return result;
    }

    std::vector<std::vector<llama_token>> generated;
    std::vector<std::vector<Time>> emissions;
    Probe* probe = nullptr;

private:
    Time dispatch(const std::vector<WorkItem>& items, bool split) {
        if (!split) return phase(items);
        Time total = 0;
        for (const auto& item : items) total += phase({item});
        return total;
    }

    llama_token inspect(int row, std::size_t id, llama_token sampled) {
        auto& p = *probe;
        const auto position = generated[id].size() + 1;
        if (position < p.position) return p.reference.at(position - 1);
        if (position > p.position) return sampled;
        const auto* vocab = llama_model_get_vocab(model_.get());
        auto scores = llama_get_logits_ith(context_.get(), row);
        if (!scores) throw std::runtime_error("missing probe logits");
        p.rows = buffer_.batch.n_tokens;
        p.slot = assigned_[id];
        p.top = sampled;
        p.second = sampled == 0 ? 1 : 0;
        const auto count = llama_vocab_n_tokens(vocab);
        for (int i = 0; i < count; ++i) {
            if (i != sampled && scores[i] > scores[p.second]) p.second = i;
        }
        p.first_logit = scores[p.top];
        p.second_logit = scores[p.second];
        if (!(p.first_logit >= p.second_logit)) throw std::logic_error("greedy token was not top ranked");
        p.past_eos = std::any_of(generated[id].begin(), generated[id].end(),
            [vocab](auto token) { return llama_vocab_is_eog(vocab, token); });
        return sampled;
    }

    Time phase(const std::vector<WorkItem>& items) {
        if (items.empty()) return 0;
        auto& batch = buffer_.batch;
        batch.n_tokens = 0;
        std::vector<std::pair<int, std::size_t>> outputs;
        for (const auto& item : items) {
            const auto id = item.request_id;
            if (lengths_.at(id) != item.context_tokens) throw std::logic_error("native KV position mismatch");
            if (assigned_[id] < 0) {
                auto slot = std::find(owners_.begin(), owners_.end(), -1);
                if (probe && probe->rotate && owners_[slots-1] == -1) slot = owners_.end()-1;
                if (slot == owners_.end()) throw std::runtime_error("out of native sequence slots");
                assigned_[id] = static_cast<int>(slot - owners_.begin());
                *slot = static_cast<int>(id);
            }
            for (TokenCount i = 0; i < item.input_tokens; ++i) {
                if (batch.n_tokens == round_tokens) throw std::runtime_error("native batch exceeds buffer");
                const auto pos = static_cast<std::size_t>(lengths_[id]++);
                const auto& prompt = prompts_.at(id);
                const auto row = batch.n_tokens++;
                batch.token[row] = pos < prompt.size() ? prompt[pos] : generated[id].at(pos - prompt.size());
                batch.pos[row] = static_cast<llama_pos>(pos);
                batch.n_seq_id[row] = 1;
                batch.seq_id[row][0] = assigned_[id];
                batch.logits[row] = item.emits_token && i + 1 == item.input_tokens;
                if (batch.logits[row]) outputs.push_back({row, id});
            }
        }
        const auto start = Clock::now();
        if (const auto rc = llama_decode(context_.get(), batch); rc != 0) {
            throw std::runtime_error("llama_decode failed with code " + std::to_string(rc));
        }
        llama_synchronize(context_.get());
        const auto end = Clock::now();
        for (const auto& [row, id] : outputs) {
            auto sampled = llama_sampler_sample(sampler_.get(), context_.get(), row);
            if (probe && probe->id == id) sampled = inspect(row, id, sampled);
            generated[id].push_back(sampled);
            emissions[id].push_back(std::chrono::ceil<std::chrono::microseconds>(Clock::now() - started_).count());
        }
        return std::max<Time>(1, std::chrono::ceil<std::chrono::microseconds>(end - start).count());
    }

    std::unique_ptr<llama_model, decltype(&llama_model_free)> model_{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> context_{nullptr, llama_free};
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler_{llama_sampler_init_greedy(), llama_sampler_free};
    BatchBuffer buffer_;
    std::vector<std::vector<llama_token>> prompts_;
    std::vector<int> assigned_, owners_;
    std::vector<TokenCount> lengths_;
    Clock::time_point started_;
    bool fixed_ = false;
};

void measure(NativeBackend& backend, const std::string& path) {
    std::ofstream out(path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << "split,phase,sequences,repeat,us,f0,f1,f2,f3,f4,f5,context_floor_sum\n";
    const auto exemplar = backend.tokenize(" A");
    for (const bool heldout : {false, true}) {
        for (const int count : {1, 2, 4}) {
            for (const int length : (heldout ? std::vector<int>{64, 256, 768} : std::vector<int>{32, 128, 512, 1024})) {
                for (const bool continuation : {false, true}) {
                    for (int repeat = -1; repeat < 5; ++repeat) {
                        std::vector<std::vector<llama_token>> prompts;
                        Batch warm, prefill, decode;
                        for (int i = 0; i < count; ++i) {
                            const auto id = static_cast<std::size_t>(i);
                            const auto n = heldout && i % 2 ? length / 2 : length;
                            const auto prefix = continuation ? n / 2 : 0;
                            prompts.emplace_back(static_cast<std::size_t>(prefix + n), exemplar.back());
                            if (prefix) warm.prefill.push_back({id, 0, prefix, false});
                            prefill.prefill.push_back({id, prefix, n, true});
                            decode.decode.push_back({id, prefix + n, 1, true});
                        }
                        backend.set_prompts(std::move(prompts), true);
                        backend.execute(warm);
                        const auto p = backend.execute(prefill);
                        const auto d = backend.execute(decode);
                        const auto row = [&](const char* phase, const std::vector<WorkItem>& items, Time us) {
                            out << (heldout ? "test" : "train") << ',' << phase << ',' << count << ',' << repeat << ',' << us;
                            for (const auto feature : timing_features(items)) out << ',' << feature;
                            TokenCount floors = 0;
                            for (const auto& item : items) floors += item.context_tokens / 32;
                            out << ',' << floors << '\n';
                        };
                        if (repeat >= 0) {
                            row("prefill", prefill.prefill, p.prefill_us);
                            row("decode", decode.decode, d.decode_us);
                        }
                        out.flush();
                    }
                }
            }
        }
    }
}

std::vector<std::vector<llama_token>> chat_prompts(NativeBackend& backend) {
    const auto chat = [&backend](const std::string& prompt) {
        return backend.tokenize("<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n");
    };
    return {chat("Name three colors. Keep the answer short."),
            chat("Write a long story about a small dog who is lost in a city."),
            chat("What is 2+2? Answer with one number."),
            chat("What is the capital of Italy? Answer with one word."),
            chat("Name a planet. Answer with one word.")};
}

Engine live_engine(NativeBackend& backend, bool fixed, Admission admission = Admission::fifo,
                   TokenCount budget = capacity) {
    const auto prompts = chat_prompts(backend);
    backend.set_prompts(prompts, fixed);
    Scheduling scheduling;
    scheduling.kv = KvPolicy::maximum;
    scheduling.admission = admission;
    scheduling.model_stop = true;
    Engine engine({budget, slots, round_tokens, 0}, backend, scheduling);
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        engine.submit({i < 4 ? 0 : 1000, static_cast<TokenCount>(prompts[i].size()), 1,
                       fixed ? (i == 1 ? 32 : 8) : 64});
    }
    return engine;
}

void diagnose(NativeBackend& backend, const std::string& path) {
    std::ofstream out(path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << std::setprecision(9)
        << "mode,request,position,repeat,variant,slot,rows,past_eos,top,second,logit1,logit2,margin,prefix\n";
    for (const bool fixed : {true, false}) {
        const std::size_t id = fixed ? 3 : 1;
        const std::size_t position = fixed ? 8 : 27;
        live_engine(backend, fixed).run(Policy::fcfs);
        const auto reference = backend.generated[id];
        for (int repeat = 0; repeat < 3; ++repeat) {
            for (std::string variant : {"fcfs","fcfs_rotated","continuous","rotated","split_prefill","split_decode","split_both"}) {
                Probe p{id, position, reference};
                p.rotate = variant == "rotated" || variant == "fcfs_rotated";
                p.split_prefill = variant == "split_prefill" || variant == "split_both";
                p.split_decode = variant == "split_decode" || variant == "split_both";
                backend.probe = &p;
                const auto policy = variant.find("fcfs") == 0 ? Policy::fcfs : Policy::continuous;
                live_engine(backend, fixed).run(policy);
                backend.probe = nullptr;
                if (p.top < 0) throw std::logic_error("probe did not reach target");
                out << (fixed ? "fixed" : "natural") << ',' << id+1 << ',' << position << ','
                    << repeat << ',' << variant << ',' << p.slot << ',' << p.rows << ',' << p.past_eos
                    << ',' << p.top << ',' << p.second << ',' << p.first_logit << ',' << p.second_logit
                    << ',' << p.first_logit-p.second_logit << ',';
                for (std::size_t i = 0; i < position-1; ++i) out << backend.generated[id][i] << ' ';
                out << '\n';
            }
        }
    }
}

void fusion(NativeBackend& backend, const std::string& path) {
    std::ofstream out(path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << "policy,repeat,kv_limit,request,admitted_us,output,wall_us,ttft_us,peak_kv,peak_reserved\n";
    const auto prompts = chat_prompts(backend);
    // A and B miss the logical KV limit by one slot. A and a short job fit.
    const auto budget = static_cast<TokenCount>(prompts[0].size() + prompts[1].size()) + 7 + 31 - 1;
    struct Trial { const char* name; Policy batching; Admission order; };
    const std::vector<Trial> trials{
        {"fcfs", Policy::fcfs, Admission::fifo}, {"static", Policy::static_batch, Admission::fifo},
        {"fifo", Policy::continuous, Admission::fifo}, {"backfill", Policy::continuous, Admission::backfill},
        {"predicted-short", Policy::continuous, Admission::predicted_short}};
    for (int repeat = -2; repeat < 5; ++repeat) {
        for (std::size_t i = 0; i < trials.size(); ++i) {
            const auto& trial = trials[(i + static_cast<std::size_t>(repeat + 2)) % trials.size()];
            auto engine = live_engine(backend, true, trial.order, budget);
            const auto start = Clock::now();
            const auto run = engine.run(trial.batching);
            const auto wall = std::chrono::ceil<std::chrono::microseconds>(Clock::now() - start).count();
            if (run.metrics.generated_tokens != 64 || run.metrics.peak_reserved_tokens > budget)
                throw std::logic_error("invalid fusion trial");
            if (repeat < 0) continue;
            for (std::size_t j = 0; j < prompts.size(); ++j) {
                const auto& row = run.requests.at(j);
                out << trial.name << ',' << repeat << ',' << budget << ',' << j+1 << ',' << row.admitted_us
                    << ',' << row.output_tokens << ',' << wall << ',' << backend.emissions[j].front() - (j < 4 ? 0 : 1000)
                    << ',' << run.metrics.peak_kv_tokens << ',' << run.metrics.peak_reserved_tokens << '\n';
            }
        }
    }
}

void live(NativeBackend& backend, const std::string& path) {
    std::ofstream out(path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << "mode,policy,repeat,request,input,output,first_us,finish_us,wall_us,output_max,arrived_us,wall_first_us,wall_last_us,tokens\n";
    std::ofstream trace(path + ".events.csv");
    trace.exceptions(std::ios::failbit | std::ios::badbit);
    trace << "mode,policy,repeat,time_us,request,event,tokens,kv_used,kv_reserved\n";
    std::ofstream answers(path + ".txt", std::ios::binary);
    answers.exceptions(std::ios::failbit | std::ios::badbit);
    for (const bool fixed : {true, false}) {
        const auto prompts = chat_prompts(backend);
        std::vector<std::vector<llama_token>> reference;
        for (const auto policy : {Policy::fcfs, Policy::continuous}) {
            for (int repeat = -2; repeat < 3; ++repeat) {
                auto engine = live_engine(backend, fixed);
                const auto start = Clock::now();
                const auto result = engine.run(policy, true);
                const auto wall = std::chrono::ceil<std::chrono::microseconds>(Clock::now() - start).count();
                if (repeat < 0) continue;
                const auto mode = fixed ? "fixed" : "natural";
                const auto name = policy == Policy::fcfs ? "fcfs" : "continuous";
                if (reference.empty()) reference = backend.generated;
                if (backend.generated != reference) {
                    std::cerr << "Token comparison differs for " << mode << '/' << name << " repeat " << repeat << '\n';
                }
                for (std::size_t i = 0; i < prompts.size(); ++i) {
                    const auto& row = result.requests.at(i);
                    out << mode << ',' << name << ',' << repeat << ',' << i+1 << ',' << prompts[i].size() << ','
                        << row.output_tokens << ',' << row.first_token_us << ',' << row.finished_us << ',' << wall
                        << ',' << (fixed ? (i == 0 || i >= 2 ? 8 : 32) : 64) << ',' << (i < 4 ? 0 : 1000) << ','
                        << backend.emissions[i].front() << ',' << backend.emissions[i].back() << ',';
                    for (auto token : backend.generated[i]) out << token << ' ';
                    out << '\n';
                    if (repeat == 0) answers << mode << '/' << name << '/' << i+1 << "\n" << backend.text(i) << "\n\n";
                }
                for (const auto& event : result.events) {
                    trace << mode << ',' << name << ',' << repeat << ',' << event.time_us << ',' << event.request_id+1 << ','
                          << event.type << ',' << event.tokens << ',' << event.used << ',' << event.reserved << '\n';
                }
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::invalid_argument("usage: llama_native bench|live|probe|fusion MODEL GPU OUTPUT.csv");
        NativeBackend backend(argv[2], argv[3]);
        const std::string mode(argv[1]);
        if (mode == "bench") measure(backend, argv[4]);
        else if (mode == "live") live(backend, argv[4]);
        else if (mode == "fusion") fusion(backend, argv[4]);
        else if (mode == "probe") diagnose(backend, argv[4]);
        else throw std::invalid_argument("unknown mode");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
