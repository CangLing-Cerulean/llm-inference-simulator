# 大模型推理引擎仿真系统及其性能优化

课程大作业题目二。C++17 离散事件引擎支持 FCFS、静态批处理和连续批处理，共享请求流、执行后端和资源上限。扩展实验研究分块 Prefill、未知输出长度下的 KV Cache 管理、自适应调度，以及 QUBO 选择待执行批次。通过实测拟合阶段耗时，也可用同一 C++ 调度器驱动本地 Qwen 模型。

**V4 融合版**　[设计文档](设计文档.docx)　[五页汇报](汇报.pptx)　[验收记录](docs/验收记录.md)　[Windows 可执行程序](bin/llm_sim.exe)

本版融合小组两份 C++ 实现。[Mu-yin 的版本](https://github.com/Mu-yin/llm-inference-simulator/blob/abe90ca06e8b8408e48f657e933cee60102dc561/sim.cpp)提供请求状态封装、调度策略接口、补位与短请求优先算法、离线两批 QUBO 的设计。[原 V3](https://github.com/CangLing-Cerulean/llm-inference-simulator/tree/ea0a294e1130732665878438b1f4849e0b010f24)提供仿真时钟、KV 恢复、在线规划、校准和真实模型执行。所有融合实验统一使用下文的 V4 计时与资源定义。

## 面向对象设计

```mermaid
classDiagram
    Engine --> BatchingPolicy : 批次规则
    Engine --> AdmissionPolicy : 请求选择
    Engine --> ExecutionBackend : 执行批次
    Engine *-- RequestState : 每次运行
    Engine *-- KVCacheManager : 每次运行
    BatchingPolicy <|-- FcfsPolicy
    BatchingPolicy <|-- StaticPolicy
    BatchingPolicy <|-- ContinuousPolicy
    AdmissionPolicy <|-- FifoPolicy
    AdmissionPolicy <|-- BackfillPolicy
    AdmissionPolicy <|-- ShortFirstPolicy
    AdmissionPolicy <|-- PlannerPolicy
    ExecutionBackend <|-- SimulatedBackend
    ExecutionBackend <|-- CalibratedBackend
    ExecutionBackend <|-- NativeBackend
```

[引擎](src/engine.cpp)保存原始请求，每次运行创建独立的 [RequestState](include/llm_sim/request.hpp) 和 [KVCacheManager](include/llm_sim/kv_cache.hpp)。[策略对象](include/llm_sim/scheduler.hpp)从只读候选快照选择请求 ID。引擎复核队列和预算，缓存管理器按请求检查分配量。调用方拥有后端并保证其生命周期覆盖引擎。

```cpp
// 引入 llm_sim/scheduler.hpp 后，在 llm_sim 命名空间下运行
SimulatedBackend backend;
Engine engine({9, 4, 6}, backend);
engine.submit({0, 3, 4});
engine.submit({100, 3, 3});
engine.submit({150, 1, 1});
ContinuousPolicy batching;
auto fifo = engine.run(batching, FifoPolicy{}, true);
auto fill = engine.run(batching, BackfillPolicy{}, true);
```

第 262 μs，KV 还剩 3 个槽位，第 2 条需要 5 个，第 3 条只需 1 个。FIFO 停在队首，Backfill 让第 3 条先进入。保持同一个引擎和请求流即可观察两种策略的差别。

## 离线演示

在 Windows x64 上解压后，用 PowerShell 7 进入项目目录。模拟程序可以直接运行。

```powershell
./bin/llm_sim.exe --help
./bin/llm_sim.exe --workload examples/backfill.csv --policy continuous --kv 9 --batch 4 --step-tokens 6 --admission fifo --trace
./bin/llm_sim.exe --workload examples/backfill.csv --policy continuous --kv 9 --batch 4 --step-tokens 6 --admission backfill --trace
./bin/llm_sim.exe --scenario mixed --policy continuous --kv-policy maximum --admission predicted-short
./bin/llm_sim.exe --scenario demo --batch 2 --kv 11 --step-tokens 10 --trace --out demo-output
./bin/llm_sim.exe --scenario all --out baseline-output
./bin/llm_sim.exe --scenario mixed --policy continuous --prefill-chunk 128 --kv 2048 --kv-policy predicted
./bin/llm_sim.exe --scenario mixed --policy continuous --kv 4096 --kv-policy maximum --admission qubo --dump-qubo planner --quiet-trace --out selected
```

打开 [离线实验展示](visualization/index.html) 查看时间轴、KV 曲线、容量扫描和真机对照。三请求演示中，连续批处理在 1204 μs 补入第 3 条请求，同轮继续第 1 条的 Decode。总耗时分别为 FCFS 4986 μs、静态批处理 3986 μs、连续批处理 3236 μs。

## 构建与复验

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
./build.ps1 -Test
python -B experiments/acceptance.py --exe build/llm_sim.exe --out replay/simulation
python -B experiments/fusion.py
python -B experiments/calibrate.py results/final/native/bench.csv replay/calibration
python -B experiments/verify_native.py results/final/native replay/calibration/coefficients.txt build/llm_sim.exe
```

基础运行仅需可执行程序。重编译使用支持 C++17 的 g++。实验脚本使用 Python 3 标准库。CMake 构建入口为 `cmake -S . -B build/cmake`，随后执行 `cmake --build build/cmake --config Release` 和 `ctest --test-dir build/cmake -C Release --output-on-failure`。

## 仿真输入、调度与输出

- 默认生成 light、burst、mixed 三组工作负载，每组 120 条，随机种子 42。`--count` 和 `--seed` 可调整规模和样本。`--workload` 支持 UTF-8 CSV，字段为 `arrival_us,input_tokens,output_tokens[,max_output_tokens]`。
- `--kv` 设置 KV token 槽位，`--batch` 设置活跃序列数，`--step-tokens` 设置每轮处理的 token 总量。整段 Prefill 要求输入能装入一轮。开启 `--prefill-chunk N` 后，每条请求每轮最多预填充 N 个 token。Decode 优先。
- `--kv-policy oracle|maximum|dynamic|predicted` 分别使用已知长度、最大长度、按需增长和历史 P90 预测。自定义未知长度实验请提供独立的 `max_output_tokens`，三列格式按实际长度补齐上限以兼容原用例。合成工作负载使用 256 的独立上限。容量紧张时可暂停请求并重算已有上下文。
- `--adaptive prefill|batch|both` 开启自适应。默认目标间隔 2000 μs，`--target-gap-us` 可调整。上轮 Decode 超过目标的 75% 时，新接纳上限降至原来的三分之二。已在运行的请求继续执行。通过 `diagnostics.csv` 的 `reduced_limit_rounds` 查看触发次数。
- `--admission fifo|backfill|short|predicted-short|greedy|qubo` 选择入批策略。FCFS 始终逐条按到达顺序处理。Backfill 选择首个可行请求。short 只用于 oracle 对照。predicted-short 要求非 oracle 模式及独立的输出上限。短请求优先选择可行候选中估计输出最短者，同长时保留队列顺序。补位和短请求优先在队首等待满 80 ms 后停止绕行，实际等待可能更长。
- 短请求预测按输入长度分组，分界为 64、256、512。使用各组最近 128 条完成记录的下中位数，冷启动估计 32，按输出上限截断。这一估计用于排序，KV 预留仍按独立配置执行。在线贪心和 QUBO 对至多 6 个候选规划两批，执行首批后按 FIFO 补齐余位，下一轮重算。`--charge-planning` 将这两种规划器的实测规划时间计入时钟。
- 单独运行 `--dump-qubo DIR` 还会输出 offline_matrix、offline_variables、offline_plans 三份 CSV。离线实验把 A(24,28)、B(32,6)、C(8,16)、D(12,4) 分入两批，每批至多 3 个请求、首轮 55 个输入 token、90 个 KV 槽位。每个变量表示一批选择一个可行子集，约束每批恰选一个子集、每条请求恰出现一次。总完成时间包括第二批所有请求等待第一批的时间。22 位穷举与 8 个直接可行解对照，最优掩码 10、5 对应 BD 后 AC，平均 14.171 ms。
- 单独运行 `--dump-qubo DIR` 可导出手算矩阵和 40 组精确对照。与 `--admission qubo` 联用则按场景和策略导出有首批入选且候选数最多的首个实际窗口。`problem.csv` 的 assignment 为 0 代表首批，1 代表次批，−1 代表延期。矩阵采用上三角约定，能量为 constant 加上所有非零项 q×zᵢ×zⱼ。
- `--timing-profile results/final/calibration/coefficients.txt` 切换到真机校准耗时后端。校准批大小为 1、2、4，训练上下文和分块范围见测量表。超出配置范围时按外推解释。
- `--out DIR` 保存汇总、逐请求时间、输出长度预测与诊断。加 `--quiet-trace` 生成 `steps.csv`、`events.csv` 和 `decisions.csv`。使用 `--trace` 同时打印各轮。关闭跟踪后再用相同目录，旧轨迹会移入 `previous-trace-N` 子目录。
- `gaps.csv` 按请求拆分首 token 至末 token 的时间。五列分别是自身参与的 Decode、其他请求的 Decode、其他请求的 Prefill、自身重算和计入时钟的规划。暂停期间继续计时，共享阶段只计一次。

吞吐使用第一个到达至最后一个完成的整体时长。TTFT 从到达计至首 token。TPOT 对每条输出至少两 token 的请求计算首尾平均间隔，再对请求平均。P99 生成间隔将所有相邻输出间隔合并计算。Prefill 写入 P 个 KV 槽位并生成首 token，之后每轮用上一个输出生成下一个，O 个输出最多占用 P+O−1 槽位。活跃请求的实际占用和调度器预留分别记账。

## 融合实验

[配对汇总](results/final/fusion/summary.csv)与[逐次记录](results/final/fusion/trials.csv)覆盖密集、混合、KV 紧张和长请求等待四种负载，每种 30 个种子（300–329），每组 72 条请求。固定批上限 8、单轮 512、分块 128，前两种场景 KV 3072，后两种 800。每组比较五种最大预留策略和两种已知输出策略，各自与同一 KV 模式的 FIFO 配对。变化率取逐种子相对变化的中位数。仿真不计规划时间。weighted_step_peak_pct 表示按轮时长加权的轮内 KV 峰值占容量的百分比。

混合负载中，预测短请求优先有 26/30 组降低平均总时延，配对变化中位数为 −2.14%，吞吐量变化为 −0.15%。密集负载下 Backfill 和 FIFO 的平均总时延相同。长请求等待场景中，QUBO 的平均总时延降低 30.79%，同时最大排队时间增加 8.77%。另有 28 次[校准后端回放](results/final/fusion/calibrated.csv)，其中批大小超过 4 的部分为外推。

## 真机验证

V4 的 [Qwen 补位实验](results/final/fusion/native_summary.csv)使用 77 个逻辑 KV 槽位，模型物理上下文维持 8192。固定生成 64 个 token，各策略预热 2 次，再交错测量 5 次。相比连续批处理 FIFO，Backfill 的吞吐中位数从 239.0 升至 255.1 token/s，平均首 token 时延中位数从 133.4 降至 49.9 ms。第 2 条长请求的首 token 时延从 47.3 升至 123.5 ms。该实验专门制造队首阻塞，结果限于这五条提示词。用下方脚本的 `-Mode fusion` 可单独复测，然后运行 `python -B experiments/fusion.py --native-only --out replay/native`。下方自然停止与校准数据沿用 V3 的独立真机测量，已在 V4 复核。

可选运行需要本地 Qwen2.5-0.5B-Instruct Q4_K_M GGUF、llama.cpp `ac4cdde` Windows x64 DLL 和对应 C/C++ 头文件。实际测量使用 RTX 5060 Laptop 的 Vulkan 后端。所需头文件为 [llama.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/ac4cdde/include/llama.h) 和同提交下的 [GGML 头文件](https://github.com/ggml-org/llama.cpp/tree/ac4cdde/ggml/include)。把这些头文件放在同一目录。脚本参数可指定运行库、头文件、模型和设备。包内保留全部测量数据，评阅者可直接离线复验。

```powershell
./experiments/run_native.ps1 -Runtime <DLL目录> -Headers <头文件目录> -Model <GGUF路径> -OutputDirectory replay/native
python -B experiments/calibrate.py replay/native/bench.csv replay/calibration
python -B experiments/verify_native.py replay/native replay/calibration/coefficients.txt build/llm_sim.exe
```

原生实验把实际 token 随批次传给 llama.cpp，直接做 Prefill、Decode、采样和 KV 清理。5 条预定义请求中前 4 条同时到达，第 5 条在累计模型执行时间达到 1000 μs 后参与调度。模型计时只含同步的 llama_decode 调用，整组吞吐按墙钟统计，含采样和调度。

真机验证覆盖固定输出、自然停止、序列槽位复用和补位。两种停止方式各有一条请求在不同组批下发生 token 分歧。运行脚本的 `-Mode probe` 可单独重放这两处固定前缀，比较槽位和分阶段组批对得分的影响。对照结果见 `results/final/native/probe.csv`。计时实验与诊断实验分别运行。

## 文件索引

| 位置 | 内容 |
|---|---|
| `include/llm_sim`、`src` | 请求、批次、调度器、后端、QUBO、命令行 |
| `tests/engine_tests.cpp` | 手算时序、资源约束、未知长度与恢复、QUBO |
| `experiments` | 真机执行、拟合、验收、报告汇总与离线展示生成 |
| `results/final/simulation` | 实验矩阵、逐轮证据、QUBO 矩阵和精确验证 |
| `results/final/calibration`、`results/final/native` | 校准参数、留出配置误差、真机原始记录 |
| `docs/验收记录.md` | 功能验收、实验结果与交付验证 |
