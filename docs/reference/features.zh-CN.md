# 特性与后端支持矩阵

> English: [`features.md`](features.md)

本参考页汇总 **FlagMega 全部编译器、运行时与推理服务特性**，逐项给出**泛化性评估**（新后端是零适配直接复用、只需提供少量参数/声明，还是需要自行实现微内核/HAL），说明其**硬件能力依赖（`TargetCapability` / HAL / OS 契约）**与**当前实现限制（Implementation Limitations）**，并按全部 **9 个内置硬件后端**（15 个已注册 target）逐列标注支持情况与不支持的原因。

## 图例与后端列说明

### 泛化性评估分级

| 等级 | 对新增后端的接入成本含义 |
| --- | --- |
| **高 · 零适配** | 完全硬件无关；新后端无需编写任何专属代码或配置，直接自动继承。 |
| **较高 · 仅少量参数/声明** | 通用编译器/运行时引擎已就绪；新后端只需声明能力标志、提供 `HardwareModel` / `CostCalibration` 参数、登记拓扑/放置预设，或放开 HAL/选项开关。 |
| **中 · 需微内核或 HAL 适配** | IR、ABI 与编排框架已可移植，但各后端仍需提供平台微内核、C++ 设备工具链或 HAL 运行时适配代码。 |
| **低 · 强绑定硬件/格式** | 强依赖特定芯片指令、专有发射硬件或嵌入式二进制格式，无法在无对应硬件能力的平台上泛化。 |
| **未实现** | FlagMega 当前尚未实现该特性。 |

### 后端列说明

| 列名 | 内置 Target | 默认后端 | 已注册 HAL |
| --- | --- | --- | --- |
| **NVIDIA** | `nvidia-sm89`, `nvidia-sm90`, `nvidia-sm120` | Triton（支持 `--codegen-backend cpp`） | `NvidiaDeviceHal` |
| **AMD** | `amd-gfx1100`, `amd-gfx1151`, `amd-gfx1201` | Triton（`gfx1151` 支持 `cpp` 工具链） | `AmdDeviceHal` |
| **Ascend** | `ascend-910` (`c220`) | Triton | `AscendDeviceHal` |
| **Iluvatar** | `iluvatar-bi-v150`, `iluvatar-mr100` | Triton（`bi-v150` 支持 `cpp` 工具链） | `IluvatarDeviceHal` |
| **Enflame** | `enflame-gcu400` | Triton | `EnflameDeviceHal` |
| **Hexagon** | `hexagon-v73`, `hexagon-v81` | C++/FTT | `HexagonDeviceHal` |
| **CPU** | `cpu-aarch64` | C++/FTT | `CpuDeviceHal` |
| **SpacemiT** | `spacemit-k3` | C++/FTT | `SpacemitDeviceHal` |
| **Espressif** | `espressif-esp32p4` | C++/FTT | `BaseDeviceHal`（宿主机校验 bFLT） |

表格符号说明：

- **`✓`**：该后端已支持（若仅覆盖特定架构或单一路线，则在括号中注明范围）。
- **`✗（原因）`**：不支持，并注明具体原因（硬件本身缺少该能力、HAL/工具链/微内核尚未接入，或特性尚未实现）。

每项已实现特性均在 `tests/features/` 下对应唯一的回归测试文件（由 `tests/features/test_feature_matrix_coverage.py` 强制校验 1 对 1 同步）。一键运行全部非 GPU 特性回归：

```sh
CUDA_VISIBLE_DEVICES= python -m pytest tests/features/ -m 'not gpu and not multi_gpu' -q
```

---

## 泛化性评估总览

| 分级 | 结论 | 代表特性 |
| --- | --- | --- |
| **1. 高 · 零适配（L0–L3、L6）** | 任何新后端零修改直接复用，由 `arch/abi-and-core-purity`、`arch/portable-template-purity` 与 `arch/schedule-config-purity` 门禁强制保障。 | 12 阶段可编辑 Python IR、E-graph 重写融合、静态内存池规划、`abi.package/v1`、数值契约校验、`flagmega lint`（28 条规则）、`flagmega query`、`flagmega opt`、HTTP 服务协议、Paged KV 与 Prefix Cache 块管理、只读 `rdata` `mmap` 驻留。 |
| **2. 较高 · 仅少量参数/声明** | 核心引擎已硬件无关，放开/配置少量参数或轻量 HAL 开关即可跨后端复用——**提升泛化性的最高杠杆点**。 | 候选代价模型（`HardwareModel` / `CostCalibration`）、Shape Bucket 与动态维度、拓扑预设与网格放置、设备图捕获（`device_graph_cls` 已抽象 `NPUGraph`/`GCUGraph`，当前仅 `NvidiaDeviceHal` 开启 `supports_triton_step_graph`）、协作网格准入、算子 Profiling 开关、MTP 宿主机循环、宿主机托管查表、Triton 便携 `INT8` KV / `Block-FP8`。 |
| **3. 中 · 需微内核或 HAL 适配** | IR/ABI 共享，但执行与高性能依赖各后端提供 catalog、微内核、工具链或 HAL 胶水。 | Triton/TLE 与 C++/FTT 后端、非 Triton 后端的 Ragged Continuous Batching kernel、混合 GDN/KDA/DSA 高性能 kernel、MoE 冷专家卸载与 LRU 缓存（目前绑定 `nvidia-sm120` NVFP4 pinned bank）、DFlash2 高速路径、GGUF/IQ4_XS/K-Quant 微内核、L2 预取模板、多卡 FlagCX 集合通信。 |
| **4. 低 · 强绑定硬件/格式** | 依赖特定芯片指令或厂商 DSP/嵌入式格式，已隔离在 `targets/<vendor>/`、`codegen/.../platforms/<vendor>/`、`ftt/arch/<vendor>/` 与 `runtime/hal/<vendor>/`。 | PDL（`sm90`/`sm120`）、TMA 硬件张量描述符（`sm90`/`sm120`）、NVFP4 Blackwell FP4、HVX/HMX 与 FastRPC 分块 `rdata`（`hexagon`）、RVV/IME2/SPERT（`spacemit-k3`）、bFLT 裸机执行体（`espressif-esp32p4`）。 |
| **5. 未实现** | 相对完整推理/卸载栈的明确空白项。 | **直接 SSD / NVMe 异步卸载**（`O_DIRECT` / `io_uring` / GPUDirect Storage / SSD KV 缓存层；当前磁盘换入换出完全依赖 Linux OS 的 `mmap` 页缓存）、抢占式 KV 换出（CPU swap）、Prefill/Decode 分离部署、非贪婪随机推测解码。 |

---

## 1. 编译器核心、IR 与架构治理

本节全部能力位于 L0–L3 与 L6 工具层，**100% 硬件无关**。

| Feature | 泛化性评估 | 是否硬件无关 / 依赖的硬件 Capability | 当前实现限制（Implementation Limitations） | 回归测试 | NVIDIA | AMD | Ascend | Iluvatar | Enflame | Hexagon | CPU | SpacemiT | Espressif |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**12 阶段可编辑 Python IR**](../design/01-ir-and-dialects.zh-CN.md#module-identity-and-serialization)（`stage`、`resume`、`replay`、`diff`） | **高 · 零适配**（各后端无需自行实现） | 硬件无关（L1/L3 核心 IR） | 加载 checkpoint 会执行 Python IR builder（仅限受信任文件）；无二进制/MLIR 通用交换格式；手工编辑必须通过 stage/dialect 强校验。 | `tests/features/compiler_core/test_editable_ir.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| [**E-graph 代数重写与图融合**](../design/02-pipeline-and-selection.zh-CN.md#equivalence-and-extraction)（`egraph`） | **高 · 零适配**（后端仅可选追加规则） | 硬件无关（L2/L3 引擎；各 target 可注册附加规则） | 等价饱和受规则集与迭代预算上限约束；代价提取为启发式静态模型，不支持跨过程全局调优或运行时实测反馈闭环。 | `tests/features/compiler_core/test_egraph_rewrites.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| [**显式数值契约与产物流水线校验**](../design/05-numerics-and-gates.zh-CN.md#keep-numerics-visible-at-the-boundary)（`verify`、`artifact verify`） | **高 · 零适配**（各后端无需自行实现） | 硬件无关（`abi.package/v1`、SHA-256） | `artifact verify` 仅校验结构、ABI 与摘要，不在设备上执行数值精度比对；端到端数值一致性需单独跑参考对比。 | `tests/features/compiler_core/test_numerical_contracts.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| [**候选枚举、代价模型与选择持久化**](../design/02-pipeline-and-selection.zh-CN.md#propose-review-commit)（`candidates`、`select`） | **较高 · 仅少量参数/声明**（提供 `HardwareModel` + `CostCalibration`） | 引擎硬件无关；消费 target 提供的 `HardwareModel` 与 `CostCalibration` | 静态解析代价模型在接近候选间可能误判，仍需真机标定；遇到未覆盖选择点直接快速失败（exit 20），不会自动合成新 kernel。 | `tests/features/compiler_core/test_candidate_selection.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| [**静态内存池与生命周期缓冲规划**](../design/04-abi-artifacts-and-runtime.zh-CN.md#physical-storage-and-bufferization)（`bufferize`） | **高 · 零适配**（只需声明 SRAM/对齐参数） | 硬件无关（L3 静态内存规划器） | 要求静态已知或有界区间 shape；kernel 内不支持动态堆分配；按区间上界规划的 scratch 池在小输入下会存在显存冗余。 | `tests/features/compiler_core/test_static_buffer_planning.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| [**架构治理与 Agent 工具链**](../design/05-numerics-and-gates.zh-CN.md#progressive-disclosure-for-agents)（`lint` 28 条规则、`query`、`opt` 双闭环） | **高 · 零适配**（仅在 taxonomy 登记厂商名） | 硬件无关（`opt` 真机调度需可见加速卡） | `flagmega opt` 真机评测依赖本地可见/租用加速卡及匹配口径基线；`lint`/`query` 为纯静态源码分析，不验证运行时性能。 | `tests/features/compiler_core/test_governance_tooling.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

---

## 2. 代码生成后端与产物打包

| Feature | 泛化性评估 | 是否硬件无关 / 依赖的硬件 Capability | 当前实现限制（Implementation Limitations） | 回归测试 | NVIDIA | AMD | Ascend | Iluvatar | Enflame | Hexagon | CPU | SpacemiT | Espressif |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**Triton / TLE 代码生成后端**](../design/03-targets-and-codegen.zh-CN.md#backend-choice-through-a-shared-package)（默认） | **中 · 需微内核或 HAL 适配**（共享便携模板；需提供 catalog 与 `DeviceHal`） | 依赖 FlagTree Triton 后端、平台 kernel catalog 与 `DeviceHal` | 强依赖匹配版本的 FlagTree 构建；首次运行有 JIT 编译预热开销；生成代码受限于对应厂商 FlagTree 编译选项与后端完备度。 | `tests/features/backends/test_triton_backend.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✗（DSP 无 Triton 后端，走 C++/FTT） | ✗（宿主机 CPU 执行 C++/FTT；Triton catalog 仅用于 IR 级选择） | ✗（RISC-V K3 执行 C++/FTT） | ✗（MCU 无 Triton 运行时） |
| [**C++ / FTT 预编译代码生成后端**](../design/03-targets-and-codegen.zh-CN.md#ftt)（`--codegen-backend cpp`） | **中 · 需微内核或 HAL 适配**（共享便携模板；需提供 `ftt/arch/<vendor>` 与工具链） | 依赖 `ftt/arch/<vendor>/` 头文件及 `build.py` 中注册的 C++ 设备编译器工具链 | 依赖宿主机安装厂商 C++ 编译器（`nvcc`/`hipcc`/`hexagon-clang++` 等）；`supports_expert_bank=False`（不支持 MoE 专家库卸载）；`cpp_programs`、`operator_profile` 或动态维度下自动禁用 C++ 图捕获；AMD `gfx1100`/`gfx1201`、Iluvatar `mr100`、Ascend、Enflame 尚未接入工具链。 | `tests/features/backends/test_cpp_ftt_backend.py` | ✓（`nvcc`） | ✓（`gfx1151` 走 `hipcc`；`gfx1100`/`gfx1201` 尚未在 `_TOOLCHAINS` 注册） | ✗（尚无 Ascend C++ 工具链与 `ftt/arch/ascend/` 头文件） | ✓（`bi-v150` 走 COREX `clang++`；`mr100` 未在 `_TOOLCHAINS` 注册） | ✗（尚无 Enflame C++ 工具链与 `ftt/arch/enflame/` 头文件） | ✓（`hexagon-clang++`） | ✓（宿主机 `g++`/`clang++`，支持 NEON/SVE） | ✓（RISC-V ELF64 工具链 + SPERT） | ✓（bFLT 交叉编译工具链） |
| [**延迟编译 C++ 动态库**](../guides/hexagon.zh-CN.md#构建环境变量)（`--no-cpp-build-library`） | **较高 · 仅少量参数/声明**（只需在 `_can_defer_library` 放开目标） | 依赖 target 标志 `_can_defer_library(target)` | 仅对 `hexagon-*` 开放；其余 C++ target 在 `compile` 阶段强制编译 `.so`/ELF，无法在无设备编译器的宿主机上做纯源码导出。 | `tests/features/backends/test_deferred_cpp_library.py` | ✗（编译期直接产出 `.so`） | ✗（编译期直接产出 `.so`） | ✗（无 C++ 后端） | ✗（编译期直接产出 `.so`） | ✗（无 C++ 后端） | ✓（支持在无 Hexagon SDK 的宿主机上先生成 C++ 源码） | ✗（编译期直接产出 `.so`） | ✗（编译期直接产出 ELF64） | ✗（编译期直接产出 bFLT） |
| [**嵌入式 / 裸机可执行打包**](../design/07-execution-and-acceleration.zh-CN.md#embedded-packaging)（bFLT / SPERT ELF64） | **低 · 强绑定硬件/格式**（厂商专属二进制与加载器） | 依赖厂商嵌入式产物格式与专用 runner | 强绑定厂商格式（ESP32-P4 要求连续 `bFLT` + SHA-256 `rdata`；K3 要求 RISC-V ELF64 + SPERT），尚无跨 MCU 的通用裸机 C/ELF 部署 ABI。 | `tests/features/backends/test_embedded_packaging.py` | ✗（宿主机加载 `.so`/Triton） | ✗（宿主机加载 `.so`/Triton） | ✗（宿主机加载 Triton） | ✗（宿主机加载 `.so`/Triton） | ✗（宿主机加载 Triton） | ✗（使用 FastRPC DSP `.so`） | ✗（使用宿主机 `.so`） | ✓（ELF64 RISC-V 共享库 + SPERT） | ✓（连续 `bFLT` runner + SHA-256 `rdata`） |
| [**设备拓扑自动探测与预设**](../vendors/index.zh-CN.md#device-topology)（`--topology`） | **较高 · 仅少量参数/声明**（登记 `DeviceTopologyProfile` 预设与 `with_topology`） | 依赖 target 实现 `with_topology` 及已注册 `DeviceTopologyProfile` | 仅覆盖部分已登记的 NVIDIA/Ascend SKU；`--topology auto` 要求计算能力/型号精确匹配，未登记的新卡需手工新增拓扑预设。 | `tests/features/backends/test_topology_probing.py` | ✓（`h20`、`h800`、`rtx4090`、`rtx5060ti`、`rtx5090`、`auto`） | ✗（尚未提供拓扑预设与 `with_topology`） | ✓（`910b-20aic`、`910b-24aic`、`910c-24aic`、`auto`） | ✗（尚未提供拓扑预设与 `with_topology`） | ✗（尚未提供拓扑预设与 `with_topology`） | ✗（固定 DSP 拓扑） | ✗（改用 `--execution-policy` 与 worker 数） | ✗（固定 K3 拓扑） | ✗（单核 MCU） |
| [**显式网格放置覆写**](../guides/distributed.zh-CN.md#显式指定-placement)（`--placement`） | **较高 · 仅少量参数/声明**（实现 `with_placement` 并声明合法网格维度） | 依赖 target 实现 `with_placement` | 编译期静态决定，修改卡数或切分轴必须重新编译 artifact；单机/端侧 target 未暴露该接口。 | `tests/features/backends/test_mesh_placement.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✗（单参与者 DSP，未实现 `with_placement`） | ✗（按 worker 数调度，未实现 `with_placement`） | ✗（未实现 `with_placement`） | ✗（未实现 `with_placement`） |

---

## 3. Shape、批处理与在线服务

| Feature | 泛化性评估 | 是否硬件无关 / 依赖的硬件 Capability | 当前实现限制（Implementation Limitations） | 回归测试 | NVIDIA | AMD | Ascend | Iluvatar | Enflame | Hexagon | CPU | SpacemiT | Espressif |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**Shape Bucket 与多桶运行时**](../design/06-shape-batching-and-serving.zh-CN.md#shape-bucketing)（`--bucket`、`MultiBucketCallGraphRuntime`） | **高 · 零适配**（产出 `abi.package/v1` 即可自动复用） | 硬件无关（IR / ABI / 多桶运行时容器均与硬件无关，按桶调度已编译 artifact） | 所有桶必须共享同一份标准 `rdata` 镜像与常规 scratch 内存池（不允许 workspace 含 packet 查找表或持久清零池）；动态桶受 `MAX_CUDA_GRAPH_TOKENS` 上限约束；超出已编译区间的输入直接报错，无运行时动态重编译兜底。 | `tests/features/serving/test_shape_bucketing.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓（C++ 多桶 prefill/decode） | ✓ | ✓（K3 多桶打包） | ✗（MCU 仅静态固定 shape） |
| [**运行时动态维度**](../design/06-shape-batching-and-serving.zh-CN.md#dynamic-dimensions)（`native_runtime_dimensions` / `flagmega_launch_dynamic`） | **较高 · 仅少量参数/声明**（ABI 通用；host 发射桩接收 `runtime_dims` 即可） | 硬件无关（ABI `dim_bounds` + 动态维发射桩） | 严格限定在编译期声明的 `[min, max]` 区间内（每次发射做边界检查）；启用动态维度会禁用 C++ 步进图捕获（`_can_capture_backend` 拒绝 `_runtime_dim_names`）；kernel tile 几何仍为静态。 | `tests/features/serving/test_dynamic_dimensions.py` | ✓ | ✓ | ✓（Triton 动态维） | ✓ | ✓（Triton 动态维） | ✓（Hexagon `valid_rows`） | ✓（C++ 动态维） | ✓（K3 动态维） | ✗（仅编译期静态 shape） |
| [**Continuous Batching 与 Ragged 执行**](../design/06-shape-batching-and-serving.zh-CN.md#continuous-batching)（`ContinuousBatchEngine`、`RaggedExecutor`、`ragged_paged_attention`） | **较高 · 仅少量参数/声明**（Triton 走共享便携 kernel）；**中 · 需微内核**（C++ 需实现 ragged attention） | 调度器与块管理器完全硬件无关；依赖 `ragged_paged_attention` 与 `ragged_kv_update` kernel | 同步单宿主机循环、decode 优先调度（`max_batched_tokens`/`max_num_seqs` 在编译期封顶）；不支持请求抢占与 CPU KV 换出（物理块不足时仅排队等待）；不支持 Prefill/Decode 分离部署、流水线并行或 token 回调内重入调度。 | `tests/features/serving/test_continuous_batching.py` | ✓（Triton ragged kernel） | ✓（便携 Triton ragged kernel） | ✓（便携 Triton ragged kernel） | ✓（便携 Triton + BI-V150 DSA 阶段） | ✓（便携 Triton ragged kernel） | ✗（尚无 Hexagon ragged attention/KV-update kernel） | ✓（`cpu_native` ragged paged attention） | ✗（尚无 K3 ragged attention kernel） | ✗（无 KV Cache 服务运行时） |
| [**Paged KV Cache 与 Prefix Cache 复用**](../design/06-shape-batching-and-serving.zh-CN.md#paged-kv-prefix-cache)（`PagedKVBlockManager`、LRU 淘汰） | **高 · 零适配**（纯宿主机页表与 LRU 块管理） | 硬件无关（宿主机页表 + `paged_attention` 状态契约） | Prefix Cache 仅复用**已填满的不可变整页**（尾部未满页需重算）；总块数在启动时静态分配；不支持跨进程/跨节点前缀共享，也不支持换出到主存或 SSD。 | `tests/features/serving/test_paged_kv_prefix_cache.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓（单请求 paged KV；无多请求 `ContinuousBatchEngine`） | ✓ | ✓（单请求 paged KV） | ✗（无 Paged KV Cache） |
| [**混合注意力与循环状态管理**](../design/06-shape-batching-and-serving.zh-CN.md#hybrid-recurrent-state)（`PagedAttention` + `GDN` + `KDA` + `DSA Indexer` + `CompositeState`） | **较高 · 仅少量参数/声明**（Triton 有便携模板）；**中 · 需微内核**（极致性能或 C++ 后端） | 状态 schema 与宿主机生命周期管理硬件无关；依赖对应算子 kernel | 循环状态槽位（`RecurrentStateSlotManager`）上限编译期固定，且不支持像 KV 页那样跨请求共享前缀；高性能特化 kernel 主要集中在 NVIDIA/AMD/Ascend/Hexagon，其余后端走便携回退。 | `tests/features/serving/test_hybrid_recurrent_state.py` | ✓（Paged + GDN + KDA + DSA） | ✓（Paged + GDN；KDA/DSA 走便携 Triton） | ✓（Paged + GDN C220） | ✓（Paged + GDN + BI-V150 DSA） | ✓（便携 Triton kernel） | ✓（Paged + Hexagon GDN 卷积） | ✓（Paged + C++ GDN/KDA） | ✗（K3 尚无 GDN/KDA/DSA kernel） | ✗（仅支持小型前馈模型） |
| [**多协议 HTTP 推理服务**](../design/06-shape-batching-and-serving.zh-CN.md#http-serving)（OpenAI / Anthropic / Ollama API、SSE 流式、`artifact export-serve`） | **高 · 零适配**（仅需在 `serving/models/hardware_catalog.py` 登记） | 硬件无关（L6 服务层；需后端运行时或 `ggml` 会话接入） | 单机服务，无内置多机路由、鉴权限流或动态 LoRA 热插拔；Hexagon/ARM 的 `ggml` 会话走单请求模式，未接入 `ContinuousBatchEngine`。 | `tests/features/serving/test_http_serving.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓（通过 `hexagon_backend` / `hexagon_ggml` 会话） | ✓（原生 C++ + `arm_ggml` 会话） | ✗（尚未接入 `serving/models` 硬件目录） | ✗（裸机 MCU，无 HTTP 服务） |

---

## 4. 执行模型、发射机制与硬件加速

| Feature | 泛化性评估 | 是否硬件无关 / 依赖的硬件 Capability | 当前实现限制（Implementation Limitations） | 回归测试 | NVIDIA | AMD | Ascend | Iluvatar | Enflame | Hexagon | CPU | SpacemiT | Espressif |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**持久化 Megakernel 与协作网格发射**](../design/07-execution-and-acceleration.zh-CN.md#cooperative-grid)（`cooperative_grid`、`grid_sync`、软件全网格屏障） | **较高 · 仅少量参数/声明**（声明 `cooperative_grid`/`grid_sync` + HAL 驻留准入） | 依赖 `cooperative_grid` + `grid_sync` 能力及 HAL 驻留准入校验 | 总 CTA 数必须严格满足设备并发驻留上限（SM/WGP/SIP 占用率），超限在加载/准备期直接报错，不会在运行时自动退化为非协作多 kernel 发射；Iluvatar COREX 因缺少 cooperative launch API 被限制在 `<= multiProcessorCount`（1 CTA/SM）。 | `tests/features/execution/test_cooperative_grid.py` | ✓（CUDA cooperative launch） | ✓（HIP cooperative + RDNA 驻留发射准入） | ✗（`ascend-910` 无 `cooperative_grid`/`grid_sync`，改用多程序分段发射） | ✓（软件全网格屏障，按 1 CTA/SM 约束；COREX 无 cooperative launch API） | ✓（GCU 协作 CTA 准入，上限为 SIP 数量） | ✓（逻辑单参与者 DSP + HVX 线程池同步） | ✓（宿主机多线程屏障模拟） | ✗（K3 顺序算子发射） | ✗（单核顺序执行） |
| [**多程序 DAG 与并发 Kernel 分区**](../design/07-execution-and-acceleration.zh-CN.md#program-dag)（`program_dag`、联合驻留） | **较高 · 仅少量参数/声明**（顺序 DAG 零适配；并发 DAG 需实现 HAL `verify_joint_dag_device`） | IR/ABI DAG 硬件无关；并发联合驻留依赖 `HAL.verify_joint_dag_device` | 并发联合驻留要求 NVIDIA 4-warp-group 粒度（或 Enflame SIP 准入）且分区在编译期静态确定；未放行后端仅顺序执行或校验拒绝。 | `tests/features/execution/test_program_dag.py` | ✓（完整并发联合 DAG + shared carveout） | ✗（`BaseDeviceHal.verify_joint_dag_device` 拒绝非 NVIDIA/Enflame 目标） | ✗（仅顺序多程序发射，无并发联合 DAG） | ✗（HAL 未实现并发联合 DAG 准入） | ✓（`EnflameDeviceHal.verify_joint_dag_device`） | ✓（Hexagon 多段流水线分派） | ✗（单调用图顺序执行） | ✗（顺序算子分派） | ✗（单执行体顺序执行） |
| [**PDL（Programmatic Dependent Launch）**](../design/07-execution-and-acceleration.zh-CN.md#pdl)（`launch_pdl`） | **低 · 强绑定硬件/格式**（NVIDIA Hopper/Blackwell 专有发射机制） | 依赖 `pdl` 能力（`sm90`/`sm120`）与 FlagTree CUDA `launch_pdl` 选项；与全网格同步互斥 | 与全网格屏障（`requires_grid_wide_sync`）严格互斥；`pipeline_schedule`、`native_phase`、`cold_stage_phase` 程序自动跳过 PDL；若当前 FlagTree `CUDAOptions` 不含 `launch_pdl` 字段则静默关闭。 | `tests/features/execution/test_pdl.py` | ✓（`sm90` / `sm120` Triton；`sm89` ✗——硬件不支持 Hopper+ PDL） | ✗（硬件无 CUDA PDL 指令） | ✗（硬件无 PDL） | ✗（硬件无 PDL） | ✗（硬件无 PDL） | ✗（硬件无 PDL） | ✗（硬件无 PDL） | ✗（硬件无 PDL） | ✗（硬件无 PDL） |
| [**设备图捕获与重放**](../design/07-execution-and-acceleration.zh-CN.md#device-graph-capture)（CUDA Graph / HIP Graph / NPU Graph / GCU Graph） | **较高 · 仅少量参数/声明**（已抽象 `device_graph_cls` 与 `supports_triton_step_graph`，需少量 HAL 接通） | 捕获框架基于 `torch.cuda.CUDAGraph`（`_can_capture_backend`）与 HAL `supports_triton_step_graph`；`device_graph_cls` 已预留 `NPUGraph`/`GCUGraph` 抽象 | 要求重放期间输入输出设备地址稳定（地址变化触发重捕获，缓存容量上限 `max(8, 2 * dim_span)`）；C++ 后端在 `cpp_programs`/`operator_profile`/动态维度下禁用；`CallGraphCapture` 当前直接构造 `torch.cuda.CUDAGraph` 且仅 `NvidiaDeviceHal` 开启 `supports_triton_step_graph`，其他加速卡尚未接通。 | `tests/features/execution/test_device_graph_capture.py` | ✓（Triton 步进图 + C++ 固定流图 + 专家库捕获图） | ✗（`AmdDeviceHal` 继承 `supports_triton_step_graph=False`，HIP Graph 尚未接通） | ✗（`AscendDeviceHal` 继承 `supports_triton_step_graph=False`，`NPUGraph` 尚未接入 `CallGraphCapture`） | ✗（`IluvatarDeviceHal` 继承 `supports_triton_step_graph=False`） | ✗（`EnflameDeviceHal` 继承 `supports_triton_step_graph=False`，`GCUGraph` 尚未接入 `CallGraphCapture`） | ✗（同步 DSP FastRPC，无流与图 API） | ✗（同步 CPU 调用，无设备图） | ✗（`SpacemitDeviceHal.supports_triton_step_graph=False`） | ✗（裸机 MCU） |
| [**硬件张量描述符 / TMA 异步拷贝**](../design/07-execution-and-acceleration.zh-CN.md#tma-tensor-map)（`tma`、`encode_tma_descriptor`） | **低 · 强绑定硬件/格式**（Hopper/Blackwell TMA 引擎与 CUDA 驱动编码器） | 依赖 `tma` 能力与 CUDA 驱动 `cuTensorMapEncodeTiled`（`runtime/hal/nvidia/tensor_map.py`） | 依赖 128 字节对齐描述符表与 CUDA 驱动 `cuTensorMapEncodeTiled`；tile 尺寸与步长须满足硬件 TMA 对齐约束；Iluvatar/CPU 基类虽声明 `tma` 标志但无对应驱动编码器。 | `tests/features/execution/test_tma_tensor_map.py` | ✓（`sm90` / `sm120`；`sm89` ✗——无硬件 TMA） | ✗（RDNA 无 TMA 硬件） | ✗（无 TMA 硬件） | ✗（target 声明了 `tma` 标志，但 `IluvatarDeviceHal` 无驱动张量描述符编码器） | ✗（无 TMA 硬件） | ✗（无 TMA 硬件） | ✗（基类能力含 `tma` 标志，CPU 实际不使用） | ✗（无 TMA 硬件） | ✗（无 TMA 硬件） |
| [**Warp 特化与硬件矩阵指令**](../design/07-execution-and-acceleration.zh-CN.md#matrix-engines)（`warp_specialize`、`wmma`、`mma_v3`、`gcu_gemm`、`hmx`、`ime2`） | **中 · 需微内核或 HAL 适配**（声明矩阵能力并提供平台微内核） | 依赖对应矩阵 ISA 能力与平台微内核 | 微内核 tile 尺寸与 K/N 整除约束因平台而异；遇到非对齐/未覆盖奇异 shape 时可能退化到低吞吐便携 kernel。 | `tests/features/execution/test_matrix_engines.py` | ✓（`sm89`/`sm90`/`sm120` 支持 `wmma`；`sm90` 支持 `mma_v3`） | ✓（`gfx1100`/`gfx1151`/`gfx1201` 支持 `wmma`；`gfx1201` 支持 `fp8_mma`） | ✓（Ascend C220 Cube/Vector，通过 Triton） | ✓（`warp_specialize` + BI-V150 SME GEMV） | ✓（`gcu_gemm` + `warp_specialize`） | ✓（`hvx` + `hmx_fp16` + `hmx_u8i8`） | ✓（NEON / SVE 点积微内核） | ✓（`rvv` + `ime2` 矩阵引擎） | ✗（仅标量 C++，无矩阵 ISA） |
| [**L2 权重预取**](../design/07-execution-and-acceleration.zh-CN.md#l2-prefetch)（`prefetch_weights`、`s_prefetch_data`） | **中 · 需微内核或 HAL 适配**（仅需提供一个小型平台预取模板） | 依赖平台预取指令模板（`platforms/<vendor>/`） | 预取距离与 slab 字节数均在编译期静态规划（主要针对 QKV/split-K 权重块）；不支持按运行时缓存未命中动态调整。 | `tests/features/execution/test_l2_prefetch.py` | ✓（PTX `prefetch.global.L2` 辅助函数） | ✓（RDNA `s_prefetch_data` 标量预取） | ✗（尚无 Ascend 预取模板） | ✗（尚无 Iluvatar 预取模板） | ✗（尚无 Enflame 预取模板） | ✗（在 FTT 内部用 HVX/L2 预取，未接入通用 prefetch 事件） | ✗（依赖 CPU 硬件预取器） | ✗（未接入 prefetch 事件） | ✗（未接入 prefetch 事件） |
| [**设备侧算子 Profiling 与类型化图追踪**](../design/07-execution-and-acceleration.zh-CN.md#operator-profiling)（`operator_profile`、`triton_trace`） | **较高 · 仅少量参数/声明**（ABI 与 `ftt::arch::global_timer64()` 通用；需放开 `backend_options.py` 校验） | ABI schema 通用；`backend_options.py` 仅放行已验证目标 | `backend_options.py` 硬性限制仅支持 `nvidia-sm90` Triton（`triton_trace`）和 `nvidia-sm120` C++（`cpp_operator_profile`）；开启 profiling 会禁用 C++ 图捕获并引入设备计时插桩开销。 | `tests/features/execution/test_operator_profiling.py` | ✓（`sm90` Triton 支持 `triton_trace`；`sm120` C++ 支持 `cpp_operator_profile`；`sm89`/`sm90`/`sm120` 支持 `cpp_max_registers`） | ✗（`backend_options.py` 校验拒绝） | ✗（`backend_options.py` 校验拒绝） | ✗（`backend_options.py` 校验拒绝） | ✗（`backend_options.py` 校验拒绝） | ✓（Hexagon 支持 `FLAGMEGA_HEXAGON_KERNEL_PROFILE=1`；通用 `cpp_operator_profile` ✗） | ✗（`backend_options.py` 校验拒绝） | ✗（`backend_options.py` 校验拒绝） | ✗（`backend_options.py` 校验拒绝） |

---

## 5. 内存管理、Offloading 与权重流式传输

| Feature | 泛化性评估 | 是否硬件无关 / 依赖的硬件 Capability | 当前实现限制（Implementation Limitations） | 回归测试 | NVIDIA | AMD | Ascend | Iluvatar | Enflame | Hexagon | CPU | SpacemiT | Espressif |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**正交 `HostHal` × `DeviceHal` 内存与搬运抽象**](../design/08-memory-offloading-and-speculative.zh-CN.md#hal-host-device-split)（`runtime/hal/host/`、`DeviceHal` 异步 DMA / 锁页 / 可选 VMM） | **高 · 零适配**（OS 侧 `HostHal`）；**较高 · 仅少量参数/声明**（新 `DeviceHal` 仅约 50 行 DMA + 锁页） | `HostHal` 封装 OS `mmap`/`madvise`/`mlock`/`pread`；`DeviceHal` 封装异步 DMA、IOMMU 锁页、`is_unified_memory` 及可选 VMM | `arch/no-direct-driver-in-memory` 禁止 `runtime/memory/**` 直接调用 `libcuda`/`libc`；Windows/macOS `HostHal` 与 Ascend/Iluvatar/Enflame 异步 DMA 钩子待按需接入。 | `tests/features/memory_offloading/test_hal_host_device_memory.py` | ✓（`LinuxHostHal` + `NvidiaDeviceHal` DMA/锁页/VMM） | ✓（`LinuxHostHal` + `AmdDeviceHal` HIP DMA/锁页） | ✓（`LinuxHostHal`；`AscendDeviceHal` DMA 钩子待接入） | ✓（`LinuxHostHal`；`IluvatarDeviceHal` DMA 钩子待接入） | ✓（`LinuxHostHal`；`EnflameDeviceHal` DMA 钩子待接入） | ✓（`LinuxHostHal` + FastRPC） | ✓（`LinuxHostHal` + `CpuDeviceHal` 统一内存零拷贝） | ✓（`LinuxHostHal` + `SpacemitDeviceHal` 统一内存零拷贝） | ✗（裸机 MCU） |
| [**只读 `rdata` 零拷贝 `mmap` 驻留**](../design/08-memory-offloading-and-speculative.zh-CN.md#mmap-residency)（`readonly_residency`、`HostHal` `MADV_WILLNEED` / `MADV_HUGEPAGE`） | **高 · 零适配**（共享 `HostHal` `mmap` 路径） | 经 `HostHal` 调用 OS 能力（`mmap` / `madvise` / `mlock`）；硬件无关 | 映射镜像严格只读（不可原地重排）；冷盘缺页仍会在 OS 缺页中断路径同步阻塞，无显式异步 IO 预取队列。 | `tests/features/memory_offloading/test_mmap_residency.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓（映射分块 `rdata` 镜像） | ✓ | ✓ | ✗（连续静态镜像直接载入 MCU） |
| [**MoE 冷专家宿主机卸载与 Pinned Bank 异步预取**](../design/08-memory-offloading-and-speculative.zh-CN.md#moe-cold-expert-offload)（`plan_offload` Pass、`mem.bank_*` IR 原语、`TieredWeightBank`、`ColdExpertPrefillStager`） | **较高 · 仅少量参数/声明**（IR/规划/运行时基于 `DeviceHal`）；**中 · 需微内核或 HAL 适配**（峰值间接槽位 `grouped_matmul` 微内核） | 编译选项驱动（`--offload` / `--weight-budget-mib`）；`mem.bank_resolve`/`bank_stage_async`/`bank_wait` IR 原语 + `TieredWeightBank` + `DeviceHal.supports_async_offload` | 暂存槽位固定上限（`STAGE_SLOTS=8`、`MAX_STAGE_SLOTS=32`），prefill 稀疏准入受限于 `PREFILL_ADMIT_MAX_TOKENS=512` / `MAX_SPARSE_ADMIT_PER_LAYER=24`、lookahead 阈值 8192 token；未命中受 PCIe H2D 带宽与锁页主存制约；C++ 后端暂未接入专家库。 | `tests/features/memory_offloading/test_moe_cold_expert_offload.py` | ✓（`sm120` Triton NVFP4 + 通用 `mem.bank_*`/`DeviceHal` 路径；C++ 后端 ✗） | ✓（IR/规划与 `AmdDeviceHal` 异步 DMA 就绪；间接槽位微内核待补） | ✗（`AscendDeviceHal` 异步 DMA 钩子待接入） | ✗（`IluvatarDeviceHal` 异步 DMA 钩子待接入） | ✗（`EnflameDeviceHal` 异步 DMA 钩子待接入） | ✗（DSP 使用分块 `rdata`，无 GPU 专家库） | ✗（权重已在主存；`is_unified_memory=True`） | ✗（权重在主存；`is_unified_memory=True`） | ✗（无 MoE 卸载） |
| [**设备侧专家 LRU 缓存**](../design/08-memory-offloading-and-speculative.zh-CN.md#expert-lru-cache)（`expert_cache`、`mem.bank_resolve` CLOCK 缓存、可选 VMM `TailBorrowController`） | **中 · 需微内核或 HAL 适配**（IR/运行时表与 `DeviceHal` VMM 通用；CLOCK 更新核需按目标/格式提供） | `mem.bank_resolve` `effect("read_write", "bank_cache")` + `DeviceHal` 锁页/DMA + 可选 `DeviceHal.supports_vmm` | 偏移表后缀受编译期 `MAX_SLOTS=256` 硬上限限制；CLOCK 更新核当前已实现 `nvidia-sm120` Triton；尚无多卡缓存协同。 | `tests/features/memory_offloading/test_expert_lru_cache.py` | ✓（`sm120` Triton + VMM 尾部借用；`sm89`/`sm90` 及 C++ ✗） | ✗（尚无 AMD 间接槽位 CLOCK 核） | ✗（未针对 Ascend 接入） | ✗（未针对 Iluvatar 接入） | ✗（未针对 Enflame 接入） | ✗（不适用） | ✗（不适用） | ✗（不适用） | ✗（不适用） |
| [**宿主机托管查表（Host-Staged Lookup Tables）**](../design/08-memory-offloading-and-speculative.zh-CN.md#host-staged-tables)（`host_staging`、`host_table_pages`——基于 `mmap` 的超大 Embedding / PLE / N-gram 表） | **高 · 零适配**（通用宿主机 `mmap` 查表 + `device_namespace` 上传） | 硬件无关的宿主机 `mmap` 查表器 + 通用设备上传（`device_namespace`）；支持 GGUF/FP8/Q8_0 按行解码 | 面向 batch-one 有状态 decode 入口设计（Embedding / PLE / N-gram）；每步在宿主机 CPU 上按行解码再 H2D 拷贝；未接入多请求 `ContinuousBatchEngine`。 | `tests/features/memory_offloading/test_host_staged_tables.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓（`hexagon_pipeline.py` 支持 PLE GGUF 托管） | ✓ | ✗（未接入 K3 宿主机 runner） | ✗（无宿主机查表） |
| [**分块 `rdata` 流式释放与 FastRPC 卸载**](../design/08-memory-offloading-and-speculative.zh-CN.md#hexagon-chunked-rdata)（`hexagon_chunks`、`flagmega_rdata_chunk_table`） | **低 · 强绑定硬件/格式**（Hexagon DSP FastRPC 内存模型） | 依赖 Hexagon DSP FastRPC 内存注册与最后读取者释放回调 | 强绑定 Hexagon 分块表与 FastRPC ABI；分块边界与最后读取者释放点在编译期静态固定，面向顺序 DSP 执行。 | `tests/features/memory_offloading/test_hexagon_chunked_rdata.py` | ✗（使用统一显存 / 锁页主机专家库） | ✗（使用显存） | ✗（使用 HBM） | ✗（使用显存） | ✗（使用 HBM） | ✓（按 FastRPC 限制切分 `rdata` 并按生命周期释放） | ✗（统一宿主机地址空间） | ✗（统一宿主机地址空间） | ✗（单块连续镜像） |
| [**直接 SSD / NVMe 异步卸载**](../design/08-memory-offloading-and-speculative.zh-CN.md#ssd-offloading)（`O_DIRECT` / `io_uring` / GPUDirect Storage / SSD KV 缓存层） | **未实现** | **尚未实现**（需独立异步块存储 IO 引擎与权重/KV 分级调度器） | 完全未实现：模型体积超过宿主机内存时无法绕过 OS `mmap` 抖动做异步 NVMe 流式加载，KV Cache 也无法溢出到 SSD。 | —（尚未实现） | ✗（尚未实现；当前磁盘按需换页仅依赖 OS `mmap` 页缓存） | ✗（尚未实现） | ✗（尚未实现） | ✗（尚未实现） | ✗（尚未实现） | ✗（尚未实现） | ✗（尚未实现） | ✗（尚未实现） | ✗（尚未实现） |

---

## 6. 推测解码与采样

| Feature | 泛化性评估 | 是否硬件无关 / 依赖的硬件 Capability | 当前实现限制（Implementation Limitations） | 回归测试 | NVIDIA | AMD | Ascend | Iluvatar | Enflame | Hexagon | CPU | SpacemiT | Espressif |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**可配置采样**](../design/08-memory-offloading-and-speculative.zh-CN.md#sampling)（`greedy`、temperature、top-k、top-p） | **高 · 零适配**（宿主机采样器 + 便携 `greedy_sample` kernel） | 宿主机采样器硬件无关（`serving/sampling.py`）+ 设备侧 `greedy_sample` kernel | 非贪婪采样需将 logits 回传宿主机后执行（存在 D2H 拷贝开销）；无设备侧束搜索（beam search）、结构化 JSON/语法约束解码或重复惩罚 kernel。 | `tests/features/speculative/test_sampling.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗（无 LLM 采样服务） |
| [**MTP 多 Token 预测推测解码**](../design/08-memory-offloading-and-speculative.zh-CN.md#mtp-speculative)（`runtime/programs/speculative.py`） | **较高 · 仅少量参数/声明**（宿主机循环通用；多 token verify bucket 编译即可用） | 宿主机推测循环硬件无关；依赖多 token verify bucket 与对应 artifact | 草稿长度严格限定 `1 <= k <= 5`；**仅支持贪婪前缀接受**（不支持随机/拒绝采样推测解码）；仅限 batch-one 流程（未接入多请求 `ContinuousBatchEngine`）；要求目标后端实现完整事务式验证与状态回滚。 | `tests/features/speculative/test_mtp_speculative.py` | ✓（已在 `sm120` Qwen3.8 27B 实测） | ✓（便携推测运行时 + Triton verify kernel 支持） | ✓（verify bucket 编译通过即可运行） | ✓（verify bucket 编译通过即可运行） | ✓（verify bucket 编译通过即可运行） | ✓（Hexagon `gdn_spec_verify` 与推测校验路径） | ✓（verify bucket 编译通过即可运行） | ✗（K3 未接入推测运行时） | ✗（不适用） |
| [**DFlash2 推测草稿器**](../design/08-memory-offloading-and-speculative.zh-CN.md#dflash2-drafter)（`dflash2_drafter`、`dflash2_speculative`） | **中 · 需微内核或 HAL 适配**（高速路径强依赖 `sm120` GEMM 与 `CUDAGraph`） | 编排逻辑可移植；高速路径依赖 `sm120` Triton GEMM 与 `CUDAGraph` | 强绑定 DFlash2 草稿 checkpoint 与 `sm120` 原生 GEMM + `CUDAGraph` 高速路径；仅支持 batch-one；非 NVIDIA 后端无法走高速路径。 | `tests/features/speculative/test_dflash2_drafter.py` | ✓（`sm120` 原生 DFlash2 GEMM + 图捕获；`sm89`/`sm90` 走便携回退） | ✗（DFlash2 运行时依赖 `torch.cuda.CUDAGraph` 与 `sm120` JIT 草稿 kernel） | ✗（依赖 CUDA Graph 与 DFlash2 kernel） | ✗（未适配 / 无 DFlash2 kernel） | ✗（未适配 / 无 DFlash2 kernel） | ✗（无 Hexagon DFlash2 草稿器） | ✗（无 CPU DFlash2 草稿器） | ✗（无 K3 DFlash2 草稿器） | ✗（不适用） |
| [**事务式推测校验与状态回滚**](../design/08-memory-offloading-and-speculative.zh-CN.md#transactional-verify)（`verify_transaction.py`） | **较高 · 仅少量参数/声明**（Eager 回滚零适配；图捕获快速路径依赖设备图支持） | 状态回滚契约硬件无关；CUDA Graph 快速路径依赖 `device.type == "cuda"` | 所有有状态层（KV + GDN/卷积）均须显式保留提交点（仅截断 KV 会被拒绝）；图捕获快速路径限定 `device.type == "cuda"` 且依赖 `CUDAGraph(keep_graph=True)`，否则退回较慢的 eager 路径。 | `tests/features/speculative/test_transactional_verify.py` | ✓（事务校验 + CUDA Graph 快速路径） | ✓（Eager 回退；CUDA Graph 路径限 `device.type == "cuda"`） | ✓（宿主机驱动 Eager 回退） | ✓（Eager 回退） | ✓（Eager 回退） | ✓（Hexagon shadow-state 校验） | ✓（Eager 回退） | ✗（K3 未接入推测校验） | ✗（不适用） |

---

## 7. 量化格式与权重导入

以下支持情况严格对应各 target 注册的 `supported_quant_encodings()` 与 kernel catalog。

| Feature | 泛化性评估 | 是否硬件无关 / 依赖的硬件 Capability | 当前实现限制（Implementation Limitations） | 回归测试 | NVIDIA | AMD | Ascend | Iluvatar | Enflame | Hexagon | CPU | SpacemiT | Espressif |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**Safetensors 与 GGUF 导入（BF16 / FP16 / FP32）**](../design/09-quantization-and-formats.zh-CN.md#checkpoint-import) | **高 · 零适配**（各后端无需自行实现） | 硬件无关（L0/L4 导入器：`llama3`、`qwen3`、`qwen3.5`、`qwen3.5_moe`、`qwen4`、`qwen4_moe`、`glm5_moe`、`minicpm5_moe`、`dflash`、`qwen3_vl`、`qwen_image_21_dit`、`qwen_image_21_vae`） | 按 `config.json` 的 `architectures`/`model_type` 显式分派（新模型架构需新增导入器）；不支持通用 ONNX / TorchExport 图导入。 | `tests/features/quantization/test_checkpoint_import.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓（小型静态模型） |
| [**Block-FP8**](../design/09-quantization-and-formats.zh-CN.md#block-fp8)（`block_fp8`） | **较高 · 仅少量参数/声明**（注册 `block_fp8` 即可走便携 Triton；峰值性能需 `fp8_mma` 微内核） | 依赖 target 注册 `block_fp8` 编码及 FP8 反量化或 `fp8_mma` 能力 | 假设分块 FP8 缩放布局；仅具备 `fp8_mma` 的目标（`sm90`/`sm120`/`gfx1201`）走原生硬件 FP8 MMA，其余走软件反量化；端侧与 CPU 目标未覆盖。 | `tests/features/quantization/test_block_fp8.py` | ✓（`sm89`、`sm90`、`sm120`） | ✓（`gfx1100`、`gfx1151`、`gfx1201`；`gfx1201` 支持原生 `fp8_mma`） | ✓（`ascend-910`） | ✓（`bi-v150`；`mr100` ✗——未注册该编码） | ✓（`gcu400`） | ✗（Hexagon 未注册，无 FP8 硬件） | ✗（`cpu-aarch64` 未注册） | ✗（`spacemit-k3` 未注册） | ✗（无 FP8 支持） |
| [**NVFP4**](../design/09-quantization-and-formats.zh-CN.md#nvfp4)（`nvfp4`） | **低 · 强绑定硬件/格式**（Blackwell 专有 FP4 张量核格式） | 依赖 `nvfp4` 编码与 Blackwell FP4 微内核 | 严格限定 `nvidia-sm120` Triton；在 `sm89`/`sm90` 与非 NVIDIA GPU 上无软件反量化回退；尚无 C++/FTT NVFP4 微内核。 | `tests/features/quantization/test_nvfp4.py` | ✓（仅 `sm120`；`sm89`/`sm90` ✗——无 Blackwell FP4 硬件） | ✗（无 NVFP4 硬件与 kernel） | ✗（无 NVFP4 硬件与 kernel） | ✗（无 NVFP4 硬件与 kernel） | ✗（无 NVFP4 硬件与 kernel） | ✗（无 NVFP4 硬件与 kernel） | ✗（无 NVFP4 kernel） | ✗（无 NVFP4 kernel） | ✗（无 NVFP4 kernel） |
| [**GGUF 经典与 K-Quant 量化**](../design/09-quantization-and-formats.zh-CN.md#gguf-quants)（`q4_0`、`q8_0`、`q4_k`、`q5_k`、`q6_k`、`q8_1`） | **中 · 需微内核或 HAL 适配**（需注册编码并提供/复用反量化与点积微内核） | 依赖 target 编码注册与对应反量化/点积微内核 | 跨后端覆盖不均衡（`q4_k`/`q5_k` 在 NVIDIA/AMD/Ascend/Enflame/Hexagon/K3 均未注册；`sm89`/`sm90` 仅注册 `q8_0`）；不支持 AWQ/GPTQ/EXL2 checkpoint 导入。 | `tests/features/quantization/test_gguf_quants.py` | ✓（`sm120`：`q4_0`/`q6_k`/`q8_0`/`q8_1`；`sm89`/`sm90`：仅 `q8_0`） | ✓（`q4_0`、`q6_k`、`q8_0`、`q8_1`；`q4_k`/`q5_k` 未注册） | ✓（`q4_0`、`q8_0`；K-quant 未注册） | ✓（`q4_0`、`q4_k`、`q5_k`、`q6_k`、`q8_0`） | ✓（`q4_0`、`q8_0`；K-quant 未注册） | ✓（`q4_0`、`q8_0`；K-quant 未注册） | ✓（`q4_0`、`q4_k`、`q5_k`、`q6_k`、`q8_0`） | ✓（`q4_0`、`q8_0`；K-quant 未注册） | ✓（`q4_0`、`q8_0`；K-quant 未注册） |
| [**IQ4_XS 重要性矩阵 4-bit 量化**](../design/09-quantization-and-formats.zh-CN.md#iq4-xs)（`iq4_xs`、`iq4_xs_q8_1`） | **中 · 需微内核或 HAL 适配**（内置便携 Triton 码本；峰值性能需平台专属查表与点积微内核） | 依赖 `iq4_xs` 编码、查表码本与 warp-row 点积 kernel | 仅在 `nvidia-sm120`、AMD RDNA 与 `cpu-aarch64` 注册；峰值性能高度依赖平台专属码本查表与点积路径（SM120 PTX / RDNA 原生 GGUF）。 | `tests/features/quantization/test_iq4_xs.py` | ✓（`sm120` 含 PTX 码本；`sm89`/`sm90` ✗——未注册） | ✓（RDNA 原生 GGUF 码本） | ✗（`ascend-910` 未注册） | ✗（Iluvatar 未注册） | ✗（Enflame 未注册） | ✗（Hexagon 未注册） | ✓（`cpu-aarch64`） | ✗（K3 未注册） | ✗（ESP32-P4 未注册） |
| [**端侧分组整数量化**](../design/09-quantization-and-formats.zh-CN.md#edge-int-quant)（`int4_gs32` / `fp16_hmx` / `w8a8_hmx` / `int16_block32`） | **低 · 强绑定硬件/格式**（Hexagon HMX / SpacemiT IME2 端侧矩阵指令） | 依赖 `int4_gs32` 编码及 `hmx_u8i8`/`hmx_fp16` 或 `ime2` 微内核 | 端侧专属格式，固定 group size 32；Hexagon prefill 强依赖 `FLAGMEGA_HEXAGON_W8A8_HMX=1`；GPU 后端无对应实现。 | `tests/features/quantization/test_edge_int_quant.py` | ✗（GPU 目标未注册） | ✗（GPU 目标未注册） | ✗（未注册） | ✗（未注册） | ✗（未注册） | ✓（`int4_gs32`、`hmx_fp16`、`hmx_u8i8`） | ✗（使用 GGUF 格式） | ✓（`int4_gs32` + `ime2` Q4 微内核） | ✗（使用 `q4_0`/`q8_0`） |
| [**量化 KV Cache（`INT8`）**](../design/09-quantization-and-formats.zh-CN.md#int8-kv-cache) | **较高 · 仅少量参数/声明**（Triton 内置便携回退）；**中 · 需微内核**（C++ 后端） | 依赖 `update_paged_attention_kv_cache` 的 INT8 打包与注意力读取支持 | 仅支持 INT8 KV（不支持 FP8 或 4-bit KV Cache）；非 NVIDIA 的 Triton 后端走便携软件舍入回退（性能低于 NVIDIA `pack_int8` PTX）；C++/Hexagon/CPU/K3 读取路径仅支持 FP16/BF16。 | `tests/features/quantization/test_int8_kv_cache.py` | ✓（NVIDIA `pack_int8` PTX 辅助 + 便携回退） | ✓（便携 Triton INT8 KV 回退） | ✓（便携 Triton INT8 KV 回退） | ✓（便携 Triton + BI-V150 DSA 阶段） | ✓（便携 Triton INT8 KV 回退） | ✗（Hexagon KV Cache 采用 FP16 token/cell-major 布局） | ✗（CPU 原生 paged attention 使用 FP16/BF16 KV） | ✗（K3 未接入） | ✗（无 KV Cache） |

---

## 8. 多芯片分布式执行

| Feature | 泛化性评估 | 是否硬件无关 / 依赖的硬件 Capability | 当前实现限制（Implementation Limitations） | 回归测试 | NVIDIA | AMD | Ascend | Iluvatar | Enflame | Hexagon | CPU | SpacemiT | Espressif |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**Mesh 张量并行与分布式 Boxing**](../guides/distributed.zh-CN.md#编译器的工作内容)（`--placement`、`distributed.*` 算子） | **较高 · 仅少量参数/声明**（分布式 IR 与 boxing 通用；需实现 `with_placement`） | L1/L3 分布式方言与放置规划硬件无关；依赖 target `with_placement` 与 boxing kernel | 仅支持编译期静态切分（加载期不可动态变更 TP 卡数）；`ContinuousBatchEngine` 尚无流水线并行（PP）微批调度器或跨机专家并行（EP）all-to-all。 | `tests/features/distributed/test_mesh_tp_boxing.py` | ✓ | ✓ | ✓ | ✓ | ✓ | ✗（单 DSP 目标） | ✗（单机多线程 worker，非多芯片 TP） | ✗（单芯片 SoC） | ✗（单核 MCU） |
| [**基于 FlagCX 的跨芯片集合通信**](../design/04-abi-artifacts-and-runtime.zh-CN.md#program-partitions-and-completion)（`FlagCX` 通信器与 peer-access 会合） | **中 · 需微内核或 HAL 适配**（运行时接口共享；需厂商 FlagCX 集合通信插件与 HAL 会合） | 依赖目标加速卡部署 `FlagCX` 运行时及多芯片 HAL/集合通信后端 | 跨芯片设备会合要求协作网格驻留与显式完成契约；直接拒绝无序的 peer-access 会合；仅在单机多卡 NVIDIA/AMD 验证（无跨机 RDMA/IB 验证，Ascend/Iluvatar/Enflame 集合通信未接入验证）。 | `tests/features/distributed/test_flagcx_collectives.py` | ✓（FlagCX + NCCL 后端；需多卡硬件） | ✓（FlagCX + RCCL 后端；需多卡硬件） | ✗（FlagCX Ascend 集合通信路径尚未在运行时/CI 中验证） | ✗（FlagCX COREX 集合通信路径尚未接入验证） | ✗（FlagCX GCU 集合通信路径尚未接入验证） | ✗（单 DSP，无跨芯片集合通信互联） | ✗（使用宿主机线程屏障，非 FlagCX） | ✗（单 SoC） | ✗（单 MCU） |

---

## 相关文档

- [实时目标与扩展矩阵](../vendors/matrix.md) —— 从源码实时生成的已注册 target、策略与配方清单。
- [目标、代码生成与微内核](../design/03-targets-and-codegen.zh-CN.md) —— 目标能力如何驱动 kernel 选择与代码生成。
- [ABI、Artifact 与运行时](../design/04-abi-artifacts-and-runtime.zh-CN.md) —— 编译器到运行时的边界契约。
- [多卡分布式指南](../guides/distributed.zh-CN.md) —— 放置策略、FlagCX 集合通信与完成契约。
