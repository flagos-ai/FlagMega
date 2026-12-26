# 架构与设计评审中心

> English: [`index.md`](index.md)

**阅读目标与耗时。** 在 10 分钟内，你将能够把一项拟议改动从所在分层边界一路追溯到归属模块、关键符号以及评审所需的证据。

**前置条件。** 如果你是第一次接触分阶段编译器，请先阅读[管线总览](../design/02-pipeline-and-selection.zh-CN.md)。浏览器即可完成本文导览；如需运行 CLI 示例，请准备源码检出环境并完成 [FlagMega 安装](../start/installation.zh-CN.md)。

```mermaid
flowchart TD
  L6["L6 · Host、CLI、Serving 与查询工具"]
  L5["L5 · 调用图运行时、适配器与设备 HAL"]
  L4["L4 · Dialect、Importer、Target 与代码生成后端"]
  R["L4 · Artifact 读取器"]
  L3["L3 · 通用 Pass、Stage 与选择机制"]
  L2["L2 · ABI、求值器、重写引擎与 E-Graph"]
  L1["L1 · 类型化 IR 与扩展契约"]
  L0["L0 · I/O 与完整性校验"]

  L6 --> L5 & L4
  L5 -->|"读取执行包"| R
  L5 --> L2
  L4 --> L3 & L2
  R --> L2
  L3 --> L2 --> L1 --> L0
```

图中箭头展示具有代表性的依赖方向。[分层评审](00-architecture.zh-CN.md)详细说明了允许跨越的边界；[实时分层依赖图](../atlas/index.md#layer-dependencies)则统计了构建本站所用源码检出中的实际 import 次数。

<a id="three-zoom-levels"></a>
## 三个缩放层级

<div class="grid cards review-cards" markdown="1">

- **缩放层级 1 · 宏观设计**

    从[设计评审](#design-reviews)中选择对应边界，明确拟议改动必须维护的不变量。

- **缩放层级 2 · 子系统模块与类型图谱**

    打开某个[子系统](../atlas/index.md#subsystems)，查看其子包依赖、核心类型与文件放置表。

- **缩放层级 3 · 模块与函数清单**

    在子系统清单中展开具体文件以查看函数签名和源码行号；使用 [Review Radar](../atlas/radar.md) 定位值得重点检视的耦合、体量与复杂度热点。

</div>

<a id="owns-and-non-goals"></a>
## 职责归属与非目标

| 评审界面 | 负责内容 | 不负责内容 |
| --- | --- | --- |
| 设计文档（Design） | 设计动因、边界划分、权衡取舍与评审问题 | 当前实时文件与符号清单 |
| 代码图谱（Code Atlas） | import 依赖边、关键类型继承关系、逐文件符号及源码链接 | 数值等价性或基准测试结论 |
| 评审雷达（Review Radar） | 可观测源码指标的排序视图 | 对架构做出通过/不通过的最终裁定 |
| 基准测试图集（Benchmark gallery） | 针对特定工作负载与设备的已发布实测证据 | 对其他 target 或上下文的性能预测 |

<a id="key-trade-offs-and-invariants"></a>
## 关键权衡与不变量

设计文档解释边界为何存在。Code Atlas 页面在文档构建时由源码自动生成，其 GitHub 链接标明了评审所对应的源码版本。同一套内省引擎也在本地检出中为 `flagmega query` 提供支持。

一条 import 边用于定位依赖；要判断该依赖是否合理，还需对照分层契约和具体调用点。高扇入的 protocol 往往标志着稳定的共享边界，而高扇出的 registry 则可能正履行其所属层负责的装配职责。

每张图表都附带独立的工作负载与测量边界。下文两个系统分别针对不同模型和 target，因此应在各自示例范围内评估对比结果。

<a id="design-reviews"></a>
## 设计评审

| 评审主题 | 子系统下钻 |
| --- | --- |
| [系统分层与五轴分类法](00-architecture.zh-CN.md) | [I/O and errors](../atlas/subsystems/io.md) · [Pattern matching and contracts](../atlas/subsystems/contracts.md) |
| [核心 IR、融合与 Dialect](01-ir-and-dialects.zh-CN.md) | [Core IR](../atlas/subsystems/ir.md) · [Dialects](../atlas/subsystems/dialects.md) |
| [分阶段管线、重写与选择](02-pipeline-and-selection.zh-CN.md) | [Passes and stages](../atlas/subsystems/passes.md) · [Evaluation and rewrite engines](../atlas/subsystems/engines.md) · [Importers](../atlas/subsystems/importer.md) |
| [Target、代码生成后端与微内核](03-targets-and-codegen.zh-CN.md) | [Targets](../atlas/subsystems/targets.md) · [Shared codegen](../atlas/subsystems/codegen.md) · [Triton](../atlas/subsystems/codegen-triton.md) · [C++](../atlas/subsystems/codegen-cpp.md) |
| [ABI、自验证 v2 Artifact 与运行时隔离](04-abi-artifacts-and-runtime.zh-CN.md) | [ABI](../atlas/subsystems/abi.md) · [Artifacts](../atlas/subsystems/artifacts.md) · [Runtime](../atlas/subsystems/runtime.md) |
| [数值契约、Lint 门禁与 Agent 查询](05-numerics-and-gates.zh-CN.md) | [Hosts and tooling](../atlas/subsystems/tooling.md) · [Review Radar](../atlas/radar.md) |
| [Shape、批处理与在线服务](06-shape-batching-and-serving.zh-CN.md) | [特性支持矩阵](../reference/features.zh-CN.md) · [推理服务指南](../guides/serving.zh-CN.md) |
| [执行模型与硬件加速](07-execution-and-acceleration.zh-CN.md) | [特性支持矩阵](../reference/features.zh-CN.md) · [Targets](../atlas/subsystems/targets.md) |
| [内存、Offloading 与推测解码](08-memory-offloading-and-speculative.zh-CN.md) | [特性支持矩阵](../reference/features.zh-CN.md) · [Runtime](../atlas/subsystems/runtime.md) |
| [量化格式与权重导入](09-quantization-and-formats.zh-CN.md) | [特性支持矩阵](../reference/features.zh-CN.md) · [Weight quantization](../atlas/subsystems/weight_quantization.md) |

<a id="published-benchmark-gallery"></a>
## 已发布基准测试图集

以下 SVG 均从 `flagmega opt figures publish` 生成的示例产物包中复制而来。如需查看密集的 trace 标签，请打开原始尺寸 SVG；如需查看多次运行记录、门禁结果与复现命令，请查阅对应示例页面。

### NVIDIA RTX 5060 Ti · Qwen3.8 27B IQ4_XS

<figure class="review-figure" markdown="1">
![RTX 5060 Ti 上不同 MTP 深度的实测 decode 吞吐量](../models/assets/qwen3.8-27b-nvidia-rtx5060ti-iq4/comparison.svg)
<figcaption markdown="1">
在单张 16 GB SM120 GPU（FlagTree `649f646c0dc5ef4c563f153425113215be359304`）上对比 FlagMega `g003` 与 `llama.cpp@aa631e0`。该 batch=1 贪心采样扫描覆盖 5 个 MTP 深度，在共享 32-token prefill 后对 127 个输出 token 测量主机侧可见的 decode 耗时。虚线柱表示缺少 Strata 端到端测量值。
[打开 SVG](../models/assets/qwen3.8-27b-nvidia-rtx5060ti-iq4/comparison.svg) ·
[方法与运行记录](https://github.com/flagos-ai/FlagMega/blob/main/examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4/README.md)
</figcaption>
</figure>

<figure class="review-figure" markdown="1">
![Qwen3.8 单次验证步的设备程序时间线](../models/assets/qwen3.8-27b-nvidia-rtx5060ti-iq4/graph-trace.svg)
<figcaption markdown="1">
`g003` 的 `verify_t6` trace 展示了单次多行验证步中的设备活动情况。上方吞吐量图表涵盖完整推测解码运行中的 draft、接受判定、状态提交与主机回读。
[打开 SVG](../models/assets/qwen3.8-27b-nvidia-rtx5060ti-iq4/graph-trace.svg)
</figcaption>
</figure>

### NVIDIA H800 · Llama 3.2 1B BF16

<figure class="review-figure" markdown="1">
![H800 上实测的 BF16 decode 吞吐量](../models/assets/llama3.2-1b-nvidia-h800-bf16/comparison.svg)
<figcaption markdown="1">
在单张 H800（SM90，FlagTree `32c8240b9201d92dbe1d39c822543a3869d62334`）上对比 FlagMega `g008` 与 Hazy Megakernels `7309cec8`。中位数取自 5 次主机侧可见的 batch=1 贪心 BF16 decode 运行，输入 32 token、输出 256 token，包含 CUDA Graph 回放、token 传回主机及流同步。
[打开 SVG](../models/assets/llama3.2-1b-nvidia-h800-bf16/comparison.svg) ·
[方法与运行记录](https://github.com/flagos-ai/FlagMega/blob/main/examples/01-llama3.2-1b/nvidia-h800-bf16/README.md)
</figcaption>
</figure>

<figure class="review-figure" markdown="1">
![H800 单次 BF16 decode 步的设备程序时间线](../models/assets/llama3.2-1b-nvidia-h800-bf16/graph-trace.svg)
<figcaption markdown="1">
单次 `g008` 设备步在统一时钟下展示了各程序的执行活动。图例区分了实测区间、包络区间与推断范围；评估主机侧可见性能请以上述端到端运行结果为准。
[打开 SVG](../models/assets/llama3.2-1b-nvidia-h800-bf16/graph-trace.svg)
</figcaption>
</figure>

<a id="code-enforced-guardrails"></a>
## 代码级强制护栏

```sh
flagmega lint --json
flagmega query deps runtime --json
flagmega query symbols runtime.programs.call_graph_runtime --json
flagmega query radar --top 15 --json
```

使用 `arch/layer-dag` 检查 import 方向，使用 `arch/runtime-isolation` 检查无编译器依赖的运行时边界。[CLI 参考](../reference/cli.zh-CN.md#query)列出了面向 op、stage、target、protocol 和文件放置的源码查询命令。

<a id="next"></a>
## 下一步

打开[系统分层与五轴分类法](00-architecture.zh-CN.md)了解 import 契约，或通过 [Code Atlas](../atlas/index.md) 直接进入你正在评审的子系统。
