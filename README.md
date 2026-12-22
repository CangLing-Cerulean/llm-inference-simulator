# 大模型推理引擎仿真系统及其性能优化

课程大作业题目二。C++17 离散事件引擎支持 FCFS、静态批处理和连续批处理，共享请求流、执行后端和资源上限。扩展实验研究分块 Prefill、未知输出长度下的 KV Cache 管理、自适应调度，以及 QUBO 选择待执行批次。通过实测拟合阶段耗时，也可用同一 C++ 调度器驱动本地 Qwen 模型。

## 面向对象设计

`Engine` 封装请求提交、队列调度和资源状态，通过 `ExecutionBackend` 抽象接口提交 `Batch`。预设耗时、校准耗时和真实模型后端分别实现该接口，体现继承与运行时多态。`Request`、`WorkItem`、`StepTiming` 和 `Run` 表达请求、单轮工作、执行耗时与运行结果。引擎持有后端引用，由入口负责创建并管理后端生命周期。

普通命令行程序使用预设或校准后端，真实模型后端由独立的原生实验程序编译运行。核心声明见 [engine.hpp](include/llm_sim/engine.hpp)，实现见 [engine.cpp](src/engine.cpp)。

设计与结果见 [设计文档](设计文档.docx)、[五页汇报](汇报.pptx) 和 [验收记录](docs/验收记录.md)。

## 离线演示

在 Windows x64 上解压后，用 PowerShell 7 进入项目目录。模拟程序可以直接运行。

```powershell
./bin/llm_sim.exe --help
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
python -B experiments/calibrate.py results/final/native/bench.csv replay/calibration
python -B experiments/verify_native.py results/final/native replay/calibration/coefficients.txt build/llm_sim.exe
```

基础运行仅需可执行程序。重编译使用支持 C++17 的 g++。实验脚本使用 Python 3 标准库。CMake 构建入口为 `cmake -S . -B build/cmake`，随后执行 `cmake --build build/cmake --config Release` 和 `ctest --test-dir build/cmake -C Release --output-on-failure`。

## 仿真输入、调度与输出

- 默认生成 light、burst、mixed 三组工作负载，每组 120 条，随机种子 42。`--count` 和 `--seed` 可调整规模和样本。`--workload` 支持 UTF-8 CSV，字段为 `arrival_us,input_tokens,output_tokens[,max_output_tokens]`。
- `--kv` 设置 KV token 槽位，`--batch` 设置活跃序列数，`--step-tokens` 设置每轮处理的 token 总量。整段 Prefill 要求输入能装入一轮。开启 `--prefill-chunk N` 后，每条请求每轮最多预填充 N 个 token。Decode 优先。
- `--kv-policy oracle|maximum|dynamic|predicted` 分别使用已知长度、最大长度、按需增长和历史 P90 预测。自定义未知长度实验请提供独立的 `max_output_tokens`，三列格式按实际长度补齐上限以兼容原用例。合成工作负载使用 256 的独立上限。容量紧张时可暂停请求并重算已有上下文。
- `--adaptive prefill|batch|both` 开启自适应。默认目标间隔 2000 μs，`--target-gap-us` 可调整。上轮 Decode 超过目标的 75% 时，新接纳上限降至原来的三分之二。已在运行的请求继续执行。通过 `diagnostics.csv` 的 `reduced_limit_rounds` 查看触发次数。
- `--admission fifo|greedy|qubo` 选择批处理的接纳策略。FCFS 一律按到达顺序逐条处理。QUBO 对至多 6 个候选规划两批，执行首批后按 FIFO 补齐余位，下一轮重算。`--charge-planning` 把实测规划时间计入时钟，数值会随机器负载波动。
- 单独运行 `--dump-qubo DIR` 可导出手算矩阵和 40 组精确对照。与 `--admission qubo` 联用则按场景和策略导出有首批入选且候选数最多的首个实际窗口。`problem.csv` 的 assignment 为 0 代表首批，1 代表次批，−1 代表延期。矩阵采用上三角约定，能量为 constant 加上所有非零项 q×zᵢ×zⱼ。
- `--timing-profile results/final/calibration/coefficients.txt` 切换到真机校准耗时后端。校准批大小为 1、2、4，训练上下文和分块范围见测量表。超出配置范围时按外推解释。
- `--out DIR` 保存汇总、逐请求时间、输出长度预测与诊断。加 `--quiet-trace` 生成 `steps.csv`、`events.csv` 和 `decisions.csv`。使用 `--trace` 同时打印各轮。关闭跟踪后再用相同目录，旧轨迹会移入 `previous-trace-N` 子目录。
- `gaps.csv` 按请求拆分首 token 至末 token 的时间。五列分别是自身参与的 Decode、其他请求的 Decode、其他请求的 Prefill、自身重算和计入时钟的规划。暂停期间继续计时，共享阶段只计一次。

吞吐使用第一个到达至最后一个完成的整体时长。TTFT 从到达计至首 token。TPOT 对每条输出至少两 token 的请求计算首尾平均间隔，再对请求平均。P99 生成间隔将所有相邻输出间隔合并计算。Prefill 写入 P 个 KV 槽位并生成首 token，之后每轮用上一个输出生成下一个，O 个输出最多占用 P+O−1 槽位。活跃请求的实际占用和调度器预留分别记账。

## 真机验证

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
