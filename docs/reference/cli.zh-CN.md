# CLI 参考

> English: [`cli.md`](cli.md)

`flagmega` 是编译器的公共命令行接口，`python -m flagmega` 与之等价。使用 `--json` 可输出单行机器可读的 JSON 外壳（envelope）。

> 加载 checkpoint 会执行其中的 Python 构建代码。请仅加载受信任的 checkpoint。

<a id="output-contract"></a>
## 输出契约

```json
{"schema": "flagmega.cli/v1", "ok": true, "command": "verify", "...": "..."}
```

失败时：

```json
{"schema": "flagmega.cli/v1", "ok": false, "command": "compile",
 "error": {"code": "stage_error", "message": "...", "stage": "...", "node_id": null}}
```

| 输出模式 | 成功 | 失败 |
| --- | --- | --- |
| `--json` | 在 stdout 输出单个 JSON 对象 | 在 stdout 输出单个 JSON 对象 |
| 默认 | 在 stdout 输出格式化 JSON 或命令专属文本 | 在 stderr 输出错误消息 |

退出码属于契约的一部分：

| 退出码 | 含义 |
| --- | --- |
| 0 | 成功 |
| 10 | 无效的 IR 或 checkpoint（`IRSchemaError`、`IRVerificationError`、`CheckpointError`） |
| 20 | 不支持的决策选择（`UnsupportedSelectionError`） |
| 30 | 需要人工审阅（`ReviewRequired`） |
| 40 | 代码生成失败（`CodegenError`） |
| 50 | Artifact 失败（`ArtifactError`） |
| 60 | 运行时契约违规（`RuntimeContractError`） |
| 1 | 其他 `FlagMegaError` 或内部错误 |

<a id="commands"></a>
## 命令一览

| 命令 | 用途 |
| --- | --- |
| `verify` | 加载并校验 Python IR checkpoint。 |
| `inspect` | 显示模块摘要、元数据、recipe 与决策点。 |
| `schedule` | 显示已完成 bufferize 的 IR 的物理调用调度。 |
| `diff` | 从语义层面比较两个 checkpoint。 |
| `candidates` | 列出决策点及候选项。 |
| `select` | 写出决策覆盖计划。 |
| `import` | 将模型 checkpoint 导入为可编辑的 Python IR。 |
| `stage` | 仅运行一个具名编译阶段。 |
| `compile` | 导入或加载 IR，并端到端执行编译。 |
| `resume` | 从 Python checkpoint 继续编译。 |
| `replay` | `resume` 的别名，行为完全一致。 |
| `artifact verify` | 校验 artifact 目录。 |
| `artifact compact-sources` | 导出可供推理服务的 artifact，并剥离 `assets/sources/` 中未被引用的原始 checkpoint 字节。 |
| `artifact build-hexagon` | 将 GGUF 模型 recipe 编译为单个链接后的 Hexagon program 库以及逐分片 `ggml-flagos` manifest。 |
| `artifact export-serve` | 导出精简的纯服务二进制 artifact（`flagmega.serve-artifact/v1` 或 `flagmega.hexagon-ggml-serve/v1`）。 |
| `artifact precompile-cubins` | 预编译并将 Triton kernel 二进制（`.cubin`/`.hsaco`）打包进 `assets/cubins/`，实现零 JIT 启动。 |
| `artifact publish` | 打包纯服务 artifact 并按每变体独立分支的布局发布至 Hugging Face。 |
| `artifact refresh-codegen` | 基于已校验的只读资产重新构建 Triton 代码。 |
| `artifact run` | 在设备上运行可执行 artifact；可选导出 TTGIR。 |
| `analyze` | 分析 artifact 中的每个 kernel；采集固定的 TTGIR 证据。 |
| `lint` | 检查源码架构、分类规范、代码风格与技术债预算。 |
| `query` | 查询源码定义、依赖关系、放置规范与变更 recipe。 |
| `opt` | 驱动优化运行（任务契约、循环、作业、门禁与图表）。 |
| `serve` | 从模型仓库拉取与硬件匹配的 artifact，并提供兼容 Ollama 的 HTTP API。 |

<a id="shared-compiler-options"></a>
## 共享编译选项

以下选项由 `stage`、`compile`、`resume` 和 `replay` 共同支持：

| 选项 | 含义 |
| --- | --- |
| `--target NAME` | 目标名称；默认为 `nvidia-sm90`。可选项包含面向 Ascend 910B 与 910C 的 `ascend-910`。 |
| `--topology PROFILE` | 为目标平台选择设备拓扑预设。`auto` 会探测 Ascend 的首块可见 NPU 或 NVIDIA 的首块可见 CUDA 设备。NVIDIA 探测要求计算能力精确匹配。预设名称参见[目标后端](../vendors/index.zh-CN.md#device-topology)。除非同时提供 `--placement`，否则该拓扑会更新默认协作放置方案。 |
| `--placement SPEC` | 显式物理放置规格，例如 `cyx=4x8x16/cbb`；目标必须支持该规格。 |
| `--work-dir DIR` | 转储/诊断输出目录；设置转储标志时必须提供。 |
| `--bufferize-opt-level {fast,optimized}` | 内存分配策略；必须在 bufferize 之前设置。 |
| `--dump-flags FLAGS` | 逗号分隔的标志：`pass-ir,compile,rewrite,egraph-cost,evaluator,schedule,codegen,all`。 |
| `--emit-every-stage` | 兼容性别名，相当于添加 `compile` 转储标志。 |
| `--require-review` | 遇到决策点时停止并返回退出码 30。 |
| `--shape-bucket-segment N` | 在第 N 个分段处特化已声明的 shape bucket。在 `resume` 时也接受符号化的 `packed` checkpoint。 |
| `--require-adapter-free` | 要求在打包/分布后运行时不存在表示适配器（representation adapter）。 |
| `--json` | 输出单行 JSON。 |

Codegen 选项：

| 选项 | 含义 |
| --- | --- |
| `--codegen-backend {triton,cpp}` | 选择后端专属 pass、提案以及生成可执行源码所使用的后端。在 `compile`、`resume` 和 `replay` 上，ESP32-P4、`cpu-aarch64` 和 Hexagon（`hexagon-v73`、`hexagon-v81`）默认使用 `cpp`，其他内置目标默认使用 `triton`。在 `stage` 上省略该标志会让 `codegen_backend` 保持未设置（`None`），从而沿用目标定义的阶段默认行为。 |
| `--cpp-operator-profile {...}` | 独立的 eager 诊断时间戳，不适用于常规性能计时。在 `compile`、`resume` 和 `replay` 上适用于受支持的 GPU C++ 目标。ESP32-P4 示例通过其开发板运行器采集算子耗时。 |
| `--cpp-max-registers N` | 在 `compile`、`resume` 或 `replay` 生成可执行产物时，可选设置 NVIDIA C++ 每线程最大寄存器数（1–255）。 |

CPU 执行选项（仅限 `compile`，且目标为 `cpu-aarch64`）：

| 选项 | 含义 |
| --- | --- |
| `--execution-policy {emulated-grid/v1,cpu-worker/v1}` | CPU 执行策略。`cpu-worker/v1`（默认）运行 OpenMP 工作线程组；`emulated-grid/v1` 保留模拟 CTA 作为测试基准参考（oracle）。 |
| `--worker-count N` | `cpu-worker/v1` 工作线程数（1–1024）。省略时默认为宿主机每核一个工作线程。要求 `--execution-policy cpu-worker/v1`。 |
| `--weight-quantization {bf16,int8}` | 权重存储方式。默认为 `bf16`；`int8` 为仅权重的按行对称 int8 量化，要求启用 `cpu-worker/v1` 与 C++ 后端。 |

## verify

```sh
flagmega verify INPUT [--expect-stage STAGE] [--expect-dialect DIALECT] [--json]
```

加载 checkpoint，执行结构校验，并打印阶段、方言、语义哈希、入口函数、节点/函数数量、常量阶段、recipe 以及决策点统计。`--expect-stage` 与 `--expect-dialect` 用于拒绝不匹配的边界。

## inspect

```sh
flagmega inspect INPUT [--json]
```

在 `verify` 的基础上补充模块元数据、常量 recipe 以及完整的决策点信息（id、kind、owner、default、selected、alternatives）。

## diff

```sh
flagmega diff LHS RHS [--json]
```

报告 `equal`、新增/删除/变更的节点、新增/删除/变更的常量 recipe，以及两者的语义哈希。比较基于语义而非文本。

## candidates

```sh
flagmega candidates INPUT [--json]
```

列出每个决策点及其所有候选项，并给出建议执行的 `select` 命令。

## select

```sh
flagmega select INPUT --point POINT --candidate CANDIDATE --output PLAN.json \
  [--rationale TEXT] [--json]
```

写出绑定到候选标识的决策计划。该命令不会修改 IR。可通过 `stage --decisions` 消费该计划。

## import

```sh
flagmega import --model PATH [--revision REV] [--numerical-profile NAME]
  [--layer N | --full-model] [--entry NAME] [--bucket ID]
  [--buckets RANGES | --no-shape-bucket] [--max-batched-tokens N] [--max-num-seqs N]
  [--fixed-tokens N] [--context-tokens N] [--qsa-query-block N]
  [--in-place-gguf] --output FILE.py [--json]
```

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `--layer N` | 0 | 仅导入单个层。 |
| `--full-model` | 关闭 | 导入完整的解码器模型。效果上与 `--layer` 互斥。 |
| `--buckets RANGES` | 模型预设 | 逗号分隔的闭区间列表（如 `1,2-16`），或 ShapeBucket/v2 JSON 文件。 |
| `--no-shape-bucket` | 关闭 | 保留完整的有界动态区间。 |
| `--max-batched-tokens N` | 文本解码器默认为 2048 | 限制单次调用的总输入 token 数。若省略此项且提供了区间列表，则使用区间列表的上界。 |
| `--max-num-seqs N` | 文本解码器默认为 64 | 限制活跃序列数与选中 logits 的行数。 |
| `--fixed-tokens N` | 未设置 | 为静态 decode、投机验证或固定分块 prefill 导入设置每次调用的固定 token 数（仅限 `qwen4_moe`；必须不超过 KV cache 容量）。 |
| `--context-tokens N` | 模型默认 | KV cache 的 token 容量（仅限 `qwen4_moe`；必须为 KV 块大小 256 的正整数倍）。 |
| `--qsa-query-block N` | 1（逐行精确） | 可选启用的 QSA query 块大小，用于 prefill 分块上的共享稀疏注意力选择（仅限 `qwen4_moe`；必须整除 `--fixed-tokens`）。 |
| `--entry NAME` | 模型默认 | 在多入口模块中选择具名入口。 |
| `--bucket ID` | 声明默认 | 按 ID 或从 0 开始的索引记录单个桶的选择。 |
| `--numerical-profile` | `nncase` | 导入数值契约；记录在元数据中。 |
| `--in-place-gguf` | 关闭 | 通过 `InPlaceGGUFCheckpoint` 原地加载 GGUF checkpoint（而非默认的 GGUF 加载器），在磁盘上直接引用原始量化权重字节区间。 |

写出 `FILE.py` 及其可读文本伴随文件。

## stage

```sh
flagmega stage STAGE --input PATH --output PATH \
  [--decisions PLAN.json] [--codegen-backend {triton,cpp}] [compiler options]
```

仅运行一个编译阶段。`STAGE` 必须是已注册的阶段名称。`--decisions` 在消费决策的阶段应用决策计划。输出为对应阶段输出状态下的已校验 checkpoint。省略 `--codegen-backend` 会让 `codegen_backend` 保持未设置（`None`）并保留目标的阶段默认行为，其中可能包含后端专属重写。例如在 `nvidia-sm90` 上，未设置后端时可以形成 DSA attention；而在该目标上显式指定 `--codegen-backend cpp` 会跳过该重写。

大多数阶段读写 Python IR。对于 `emit-code`，需传入已同步的 checkpoint 和输出目录；如需打包只读权重，则额外传入 `--checkpoint PATH`。对于 `package`，传入已生成的 artifact 目录作为输入；将输入目录同时作为输出目录会执行原地校验。

## compile

```sh
flagmega compile (--model PATH | --input FILE.py) --output DIR \
  [--full-model | --layer N] [--entry NAME] [--bucket ID]
  [--buckets RANGES | --no-shape-bucket] [--max-batched-tokens N] [--max-num-seqs N]
  [--fixed-tokens N] [--context-tokens N] [--qsa-query-block N]
  [--numerical-profile NAME] [--revision REV] [--in-place-gguf]
  [--checkpoint PATH] [--stop-after BOUNDARY] [--emit-executable]
  [--dump-stages all|none|STAGE,...]
  [--checkpoint-integrity-report FILE] [--rdata-cache-dir DIR | --no-rdata-cache]
  [--execution-policy POLICY] [--worker-count N] [--weight-quantization MODE]
  [codegen options] [compiler options]
```

| 选项 | 说明 |
| --- | --- |
| `--model PATH` | 在一步内完成导入与编译。 |
| `--input FILE.py` | 编译已有的 checkpoint。 |
| `--checkpoint PATH` | 编译已编辑 IR 时用于物化 rdata 的源权重路径。 |
| `--stop-after BOUNDARY` | 宏观阶段名称或其 checkpoint 状态，在运行前执行校验。 |
| `--emit-executable` | 生成可执行 kernel；否则产物类型为 `compiler_ir`。 |
| `--dump-stages all\|none\|STAGE,...` | 在 `opt` 作业中保留全部阶段边界、指定阶段名称或输出状态，或禁用捕获。 |
| `--revision REV` | 透传给导入器。 |
| `--in-place-gguf` | 通过 `InPlaceGGUFCheckpoint` 原地加载 GGUF `--model` 或 `--checkpoint`（而非默认 GGUF 加载器）。 |
| `--numerical-profile` | 与 `--input` 同时使用时，必须与已保存 IR 中的记录一致。 |
| `--bucket ID` | 按 ID 或索引细化单个桶。在 `stage`、`resume` 和 `replay` 中同样可用。 |
| `--entry NAME` | 编译模型或导入的 IR 时选择具名入口。 |
| `--execution-policy POLICY` | `cpu-aarch64` 执行策略（`emulated-grid/v1` 或 `cpu-worker/v1`）；参见[CPU 执行选项](#shared-compiler-options)。 |
| `--worker-count N` | `cpu-worker/v1` 工作线程数（1–1024）；默认为宿主机每核一个工作线程。 |
| `--weight-quantization MODE` | `cpu-aarch64` 权重存储方式（`bf16` 或 `int8`）；`int8` 要求 `cpu-worker/v1` 与 C++ 后端。 |

包含多个启用桶的可执行编译会输出 `flagmega.artifact/v3`。选择单个桶或禁用分桶则会输出单包 artifact。

`--fixed-tokens`、`--context-tokens` 与 `--qsa-query-block` 应在 `import` 或 `compile --model` 时设置；`compile --input` 会从已保存的 IR 中读取这些配置。

当 `--input` 与 `--emit-executable` 同时使用时，如果编译计划包含只读数据，则必须提供 `--checkpoint`。

## resume / replay

```sh
flagmega resume --input FILE.py --output DIR \
  [--stop-after BOUNDARY] [--checkpoint PATH] [--in-place-gguf] [--emit-executable | --emit-source]
  [--dump-stages all|none|STAGE,...]
  [--checkpoint-integrity-report FILE] [--rdata-cache-dir DIR | --no-rdata-cache]
  [codegen options] [compiler options]
```

从 checkpoint 继续执行。它不会重放历史，而是直接运行剩余阶段。`--emit-source` 会将带哈希的生成 Triton 源码打包进已完成 bufferize 的 `compiler_ir` artifact 中，以便检视与发布，且不需要权重 checkpoint。当 `--checkpoint` 是需要通过 `InPlaceGGUFCheckpoint` 打开的 GGUF 文件时，请传入 `--in-place-gguf`。`replay` 是同一命令的别名。

## artifact verify

```sh
flagmega artifact verify PATH [--json]
```

加载 manifest 与最终 IR，检查 artifact/schema 版本，并核验记录的所有 section。该命令不会重新运行 codegen。

对于包含 `arm-ggml.json` 的 CIX P1 产物包，请将 `FLAGMEGA_ARM_MANIFEST_SHA256` 设为受信任的 manifest 摘要，并将 `FLAGMEGA_ARM_GGUF` 设为原始 GGUF 文件的绝对路径。校验会检查 C++ 服务描述符、全部五个 program 库、共享镜像、provider 模板以及外部 GGUF。

## artifact precompile-cubins

```sh
flagmega artifact precompile-cubins PATH [--device cuda:0] [--fast-load] [--json]
```

在 `--device` 上编译所有桶中的每一个 kernel 特化版本，并将生成的 `.cubin` 二进制、元数据 JSON 以及直接 CUDA Driver launch ABI 打包为经校验的双文件包（`PATH/assets/cubins/kernels.bin` 与 `manifest.json`）。推理服务机器可通过 `libcuda.so.1` 直接执行这些 cubin，无需安装 Triton，也不需要冷启动 JIT 编译。

## artifact export-serve

```sh
flagmega artifact export-serve PATH --output DIR [--prefill-artifact DIR ...] \
  [--precompile-cubins] [--device cuda:0] [--fast-load] \
  [--dflash2-checkpoint DIR] [--dflash2-vocab FILE] \
  [--hardware SKU] [--quantization DTYPE] [--gguf FILE] [--gguf-sha256 HEX] \
  [--model-family NAME] [--parameter-size SIZE] [--hardlink-gguf | --no-hardlink-gguf] [--json]
```

导出仅包含运行时必需文件的精简纯服务二进制 artifact：

- 对于编译产出的 FlagMega artifact（含 `artifact.json`），生成 `flagmega.serve-artifact/v1`，包含精简的 `artifact.json`、将所有源张量烘焙在内的扁平稠密 `assets/rdata.bin`，以及所需的打包 expert bank 与主机暂存表。Triton 使用双文件 `assets/cubins/` 包，C++ 使用已编译的共享库。仅用于编译的文件（`programs/*.py`、`buckets/*/ir/final.py`、`final.script`、`*_abi.json`、`assets/sources/`）会被剥离，剩余每个二进制文件均经过 SHA-256 校验。冷 NVFP4 expert 会从打包的主机 bank 暂存到设备执行。
  主机暂存的 C++ 构建可通过重复传入 `--prefill-artifact DIR` 打包固定 token 数的 program。该产物包共享 `assets/rdata_leading.bin`，并分别存储每个 program 的 `rdata_tail.bin` 与共享库。将现有 C++ 产物包作为 `PATH` 传入，可向其追加更多 prefill 桶。
  对于带有投机验证桶的 SM120 Triton artifact，`--dflash2-checkpoint` 会打包本地 drafter 以及目标 checkpoint 的 BF16 LM head。draft 词表默认取自 drafter 目录下的 `draft_vocab.txt`，也可通过 `--dflash2-vocab` 指定。输出包会声明该 provider 并与其他产物资产一并校验。
- 对于解包后的 Hexagon `ggml-flagos` 运行时包（含 `release.json` 而无 `artifact.json`），生成包含 `artifact.json` 与 `assets/` 布局的 `flagmega.hexagon-ggml-serve/v1`。它会从所有已编译的 `decode-s*/assets/ggml/manifest.txt` 文件中推导并校验 KV 上下文长度、`kv_layout=llama`、目标名称与 `block_count`；`--quantization` 默认从 `release.json` 获取（若同时传入且冲突则报错，仅当两者均省略时回退至 `q4_k_m`）；校验所有 launcher/provider 二进制、DSP skeleton、catalog 与各分片资产（`manifest.txt`、`derived.bin`、`init.bin`）；对所有打包文件（含 `--gguf`）计算哈希，并原子替换输出目录。

## artifact build-hexagon

```sh
flagmega artifact build-hexagon --model RECIPE.json --target TARGET --gguf MODEL.gguf \
  --out DIR [--context N] [--force] [--keep-weights] [--json]
```

将 JSON 描述的 GGUF 解码器模型 recipe（`flagmega.hosting.hexagon_build`）编译为单个链接后的 Hexagon program 库（`DIR/<library>`）、逐分片 `ggml-flagos` manifest（`DIR/decode-s*/assets/ggml/{manifest.txt,derived.bin,init.bin}`）以及 `DIR/parts.txt`。该命令会在删除临时 `rdata.bin` 副本前先校验每个新生成的分片 artifact（传入 `--keep-weights` 可保留它们），并在复用缓存分片前校验 `build_inputs.json`——若设置了 `--keep-weights`，还会校验保留的分片 artifact 与 `rdata.bin` 负载。

## artifact publish

```sh
flagmega artifact publish PATH --repo OWNER/REPO --hardware SKU --quantization DTYPE
  [--model-name NAME] [--branch BRANCH] [--checkpoint DIR] [--tokenizer-repo REPO]
  [--prefill-artifact DIR ...] [--min-vram-gb GB] [--flagtree-ref SHA]
  [--private | --no-private] [--endpoint URL] [--token TOKEN | --token-file FILE]
  [--staging-dir DIR] [--workers N] [--device cuda:0] [--dry-run] [--json]
```

发布 `flagmega.serve-artifact/v1` 产物包或已导出的 `flagmega.hexagon-ggml-serve/v1` artifact。它会校验每个文件的 SHA-256，将运行时文件上传到变体分支（默认为 `<hardware>-<quantization>`），并更新 `main` 分支上的 `flagmega-hub.json` 与 `README.md`。若输入是编译态 FlagMega artifact，会在发布过程中自动导出，并在需要时在 `--device` 上预编译 Triton cubin。对于编译态 C++ artifact 与 C++ 服务包，可重复传入 `--prefill-artifact DIR`，在 `T=1` decode program 之外追加固定 token 数的 prefill program。默认使用 `--private`。

## artifact refresh-codegen

```sh
flagmega artifact refresh-codegen PATH --target TARGET --codegen-backend triton \
  [--input BUFFERIZED.py] [--json]
```

利用现有已校验的只读资产重新渲染可执行 Triton artifact。多桶 artifact 会复用其既有的桶 IR 与共享只读资产。对于单桶 v2 artifact，传入替换的 `bufferized_tir` checkpoint 可以在保持只读 recipe、主机暂存与 checkpoint 标识不变的前提下，变更临时缓冲区分配与 launch 边界。目标必须与原 artifact 匹配。

## artifact run

```sh
flagmega artifact run PATH --input FILE.pt [--input FILE.pt ...] \
  --output FILE.pt [--device cuda:0] [--steps N] [--dump-ttgir DIR] [--json]
```

加载 `torch.save` 保存的张量文件并运行可执行 artifact。有状态 artifact 会保存输出字典。传入单个输入文件时，`--steps N` 会重复使用该输入运行 N 步；传入 N 个输入文件时，每个文件对应一步；其他数量组合会被拒绝。原始无状态 TIR 调用图按 ABI 顺序为每个外部参数（包括调用方分配的结果缓冲区）接收一个文件，并保存这些结果缓冲区组成的元组。该命令依赖 PyTorch。

`--dump-ttgir DIR` 会在启用 Triton IR 转储的情况下编译所有 program，将原始转储写入 `DIR/raw/` 下，并将其固定记录到 `DIR/manifest.json`（每个 program 入口对应一份带哈希的 TTGIR，并对照 artifact 目标校验）。返回的 JSON 外壳中的 `ttgir` 字段即为该 manifest。

## analyze

```sh
flagmega analyze --artifact PATH [--ttgir-evidence DIR] [--pack NAME ...] \
  [--rule NAME ...] [--format json|markdown] [--output PATH] [--skip-rdata-verify] [--json]
flagmega analyze ttgir --artifact PATH --dump-dir DIR --output DIR [--json]
flagmega analyze cubin --cache-dir DIR [--artifact DIR] [--target TARGET] [--disassemble] \
  [--pack NAME ...] [--rule NAME ...] [--format json|markdown] [--output FILE] [--skip-rdata-verify] [--json]
flagmega analyze diff --lhs FILE --rhs FILE [--format json|markdown] [--output FILE] [--json]
```

分析对象是可执行 artifact：其 launch 图中的每个 program 对应一个算子。默认的 `kernel-v1` 规则包会报告全部工作仅为逐点算术或归约的 program，以及物化了 concat 或 slice 的任意 kernel。每条发现都是确定性的，标明规则名、位置、结构化证据以及由该证据派生的指纹。`--pack`/`--rule` 用于选择子集；每个规则包声明其分析的对象类型（`artifact`、`ttgir` 或 `cubin`），若对象不匹配或名称未知则返回退出码 20。`--skip-rdata-verify` 可在不重新计算大型打包权重哈希的情况下读取 artifact。

`--ttgir-evidence DIR` 会读取固定的 TTGIR 证据目录并将其发现合并到 artifact 分析中：`triton-ttgir-v1` 规则包会对 TTGIR 中包含 `ttg.convert_layout`（编译器在不同布局间搬运数据）的每个 program 发出告警。证据必须采集自同一次构建（相同的 `artifact.json` sha256），否则命令以退出码 50 失败。返回的 JSON 外壳会新增 `ttgir` 字段，包含独立的分析文档与报告；指定 `--output` 时，JSON 文件内容为 `{"artifact": ..., "ttgir": ...}`，Markdown 文件则会渲染两份报告。若在提供证据的同时显式指定 `--pack triton-ttgir-v1`，则 `analysis` 仅包含 TTGIR 分析；未显式指定规则包时，同时返回 artifact 与 TTGIR 两份分析。

`analyze ttgir` 将 Triton 的 TTGIR 转储（`TRITON_KERNEL_DUMP=1`、`TRITON_DUMP_DIR=...`）归集为固定的证据目录：artifact 启动的每个 program 入口都必须存在一份 `ttg.target` 与 artifact 目标一致的转储。Kernel 优化仅从此固定证据中读取 `ttg.convert_layout`，绝不采信粘贴在提示词或 issue 中的转储文本。`opt profile capture` 默认会在 profile 旁固定同一份证据，并附带单个 decode step 的设备图跟踪（`graph-trace.json`）：围绕每次已准备的 launch 插入一对 CUDA event，并以该步首次 launch 为时间零点对齐。该跟踪记录实际执行了什么以及何时执行，使图规划基于真实交付的 artifact 推理，而非人工粘贴的时间线。缺少 profile 或跟踪文件时，循环无法离开 PROFILE 阶段。

`analyze cubin` 会递归读取 Triton 缓存元数据、PTX 与 SASS。使用 `--artifact` 可将扫描范围限定为匹配的 program 入口并自动推断目标，或使用 `--target` 过滤独立缓存目录。`--disassemble` 会为没有缓存 SASS 的 cubin 调用 `cuobjdump`；当工具不可用时，使用 PTX 与元数据作为回退信息。提供 artifact 时，`--skip-rdata-verify` 会跳过打包权重负载的校验。

默认的 `triton-cubin-v1` 规则包报告 `cubin/register-spill`、`cubin/low-occupancy`、`cubin/narrow-global-loads` 与 `cubin/asymmetric-pdl`。occupancy 列根据寄存器数、共享内存与 warp 数估算 NVIDIA SM89、SM90 和 SM120 上每 SM 常驻 CTA 数。使用 `--format markdown` 输出按 program 排列的表格，使用 `--output FILE` 保存报告或分析文档。

`analyze diff` 接收两份相同对象类型的 `flagmega.analysis/v1` 文档。可使用 `--output` 保存的 JSON 文件，或从 CLI JSON 中提取 `analysis` 字段；对于合并了 artifact 与 TTGIR 的文件，请从两份文件中提取相同对象类型的部分。结果按指纹记录新增与消除的发现，并在 Markdown 中仅展示指标发生变化的 program。

## schedule

```sh
flagmega schedule INPUT [--function NAME] [--json]
```

要求输入为 `bufferized_tir` checkpoint。打印所选函数的物理调用调度与运行时绑定。

## lint

```sh
flagmega lint [--changed-only] [--pack arch|taxonomy|static|style|budget|ratchet] [--rule RULE] [--json]
```

在安装了 `test` extra 的 FlagMega 源码检出目录中运行。默认执行全部 27 条规则。可重复传入 `--pack` 或 `--rule` 选择多项检查。`--changed-only` 仅报告暂存区、未暂存区与未跟踪路径上的路径级问题；跨文件检查仍读取整棵源码树；核心接口面与技术债账本问题始终报告。

| 规则包 | 规则 |
| --- | --- |
| `arch` | `arch/layer-dag`、`arch/core-purity`、`arch/plugin-isolation`、`arch/runtime-isolation`、`arch/module-hygiene`、`arch/no-runtime-kernels`、`arch/no-cross-backend-templates`、`arch/no-hardcoded-model-magic`、`arch/no-opaque-adapters-or-run-artifacts`、`arch/no-post-codegen-fusion`、`arch/ftt-arch-boundary`、`arch/abi-and-core-purity`、`arch/portable-template-purity` |
| `taxonomy` | `taxonomy/platform-vocab`、`taxonomy/platform-placement`、`taxonomy/no-redundant-affix`、`taxonomy/dtype-vocab`、`taxonomy/max-flat-files`、`taxonomy/file-extension-and-partials`、`taxonomy/transform-verb-prefix` |
| `static` | `static/jinja-ast`、`static/stubs-and-types`、`static/safety` |
| `style` | `style/ruff` |
| `budget` | `budget/file-and-dir-size`、`budget/core-surface-cap` |
| `ratchet` | `ratchet/debt-ledger-monotonic` |

Ruff 使用 `pyproject.toml` 中的配置检查整个 `src/flagmega/`。`taxonomy` 规则包检查平台与 dtype 词表、命名与放置路径、包内文件数上限、源码扩展名以及 Jinja partial 引用。

`budget` 规则包检查文件与 FTT 厂商目录大小、算子与阶段数量、目标方法与属性数以及 codegen 模板数。FlagMega 采用永久上限，所有源码规则均不设豁免。`ratchet` 还会验证历史技术债账本：本地对照 Git HEAD，CI 中对照 pull request 基准提交。

`flagmega.cli/v1` JSON 外壳包含所选规则与发现列表。每条发现包含仓库相对路径、行号、规则 ID 与说明消息。存在任何发现时 `ok` 为 `false`，退出码为 1，错误码为 `lint_error`。

在记录优化 artifact 前，请先在构建工作树中运行 `flagmega lint --json`。`flagmega opt loop artifact` 会再次检查源码 lint，并将结果记为不可豁免的 `architecture` 门禁。

## query

在 FlagMega 源码检出目录中运行。查询命令直接解析 Python 语法及相关文件，仅依赖标准库与源码树即可在 CPU 上执行。注册表信息反映当前检出版本声明的内置项。

| 命令 | 返回结果 |
| --- | --- |
| `query op NAME` | 算子定义、参数与属性，以及其在求值器、规则、pass、codegen 与测试中的源码引用。支持精确 op ID 或子串匹配。 |
| `query artifact DIR [--kernel NAME] [--section summary\|source\|ir] [--max-lines N]` | 检查 artifact 元数据与 kernel launch 选项、切片查看生成的函数源码，或展示匹配的最终 IR 调用。 |
| `query kernel NAME [--artifact DIR]` | 将 kernel、热点或算子名称追踪至编译器定义、pass、策略、codegen、模板、测试与示例基准。若提供 artifact，则补充生成源码行范围与语义检索词。 |
| `query target [NAME]` | 列出内置目标，或查看单个目标的详情，包括策略、catalog、pass、HAL、平台 kernel 与资产以及测试。 |
| `query stage [NAME]` | 按顺序展示编译管线阶段，或按名称/别名查看单个阶段，包括输入输出状态、方言、决策标志及可执行 pass 引用。 |
| `query ext [PROTOCOL]` | 扩展契约、方法签名、具体子类、结构化实现以及内置注册项。 |
| `query where --role ROLE [--platform VENDOR/ARCH] [--category CATEGORY] [--dtype FORMAT]` | 规范目录、文件命名约定、所属层级、允许导入的层级及验证命令。 |
| `query recipe [TASK]` | 可用变更 recipe 列表，或单个 recipe 的有序步骤、示例及验证命令。 |
| `query deps TARGET` | 按层级与域分组的对外内部导入、入向依赖方，以及子包内与跨子包依赖边。 |
| `query symbols TARGET` | 类基类、字段、方法、顶层函数与导入，附带源码行号与复杂度。 |
| `query radar [--top N]` | 扇出、扇入、代码行数（LOC）、函数复杂度及跨子包边数的排行榜，同时列出包含至少 14 个 Python 文件的目录。默认排行长度为 15。 |

`deps` 与 `symbols` 接受完整或简短模块名、包前缀或源码路径。放置角色（`--role`）包括 `op`、`dialect-op`、`evaluator`、`rule`、`pass`、`target`、`target-pass`、`renderer`、`microkernel`、`candidate`、`catalog`、`template`、`cuda-asset`、`runtime-kernel`、`hal`、`importer` 和 `test`。CUDA 资产使用 `nvidia/<arch>` 平台。量化格式在 microkernel 与平台专属 renderer 中体现在文件名提示里，在可移植 renderer 中体现在目录路径里。对于 `runtime-kernel` 和 `hal`，`allowed_import_domains` 列出了 L4 内允许导入的运行时 artifact 读取模块。架构 lint 门禁会强制检查适用的导入限制。

在任意子命令后加上 `--json`，即可获得 `flagmega.cli/v1` 对象，其中 `command` 为 `query`，附带 `subcommand` 名称、布尔值 `ok`，以及位于 `result` 下的结果负载。未知主题或无效放置参数会以退出码 1 退出，并返回 `code` 为 `query_error` 且含 `message` 的 `error` 对象。

`query artifact` 接受可执行 artifact 以及在 `published.json` 中具有匹配条目的轻量发布包。它以文本与语法方式读取源码和 IR。`source` 与 `ir` 分段需要提供 `--kernel`。精确入口匹配优先于大小写不敏感的子串匹配。`--max-lines` 默认为每个生成函数或全部 IR 片段合计 200 行；设为 0 可取消限制。

```sh
flagmega query op nn.rms_norm --json
flagmega query target nvidia-sm120 --json
flagmega query stage lower-tir
flagmega query ext DeviceHal
flagmega query where --role microkernel --platform nvidia/sm120 --category quantized --json
flagmega query recipe add-importer
flagmega query deps targets.nvidia.sm120 --json
flagmega query symbols src/flagmega/targets/nvidia/sm120/target.py --json
flagmega query radar --top 5 --json
```

## flagmega opt

```sh
flagmega opt SUBCOMMAND [--work-dir DIR] [--json] ...
```

优化工作流在运行目录中维护事件日志（`state/events.jsonl`）、修复后的状态快照（`state/run.json`）、冻结的任务契约（`task.frozen.yaml`）、作业目录（`jobs/`）以及派生图表（`figures/`）。所有修改状态的命令要么记录事件，要么附带原因拒绝执行。工作流概述见[开发者 skill](../agents/skill.zh-CN.md)，各阶段细节见 [`references/workflow.md`](https://github.com/flagos-ai/FlagMega/blob/main/skills/flagmega-developer/references/workflow.md)。

`opt init` 按顺序解析工作目录：`--work-dir`、`$FLAGMEGA_OPT_WORK_DIR`、当前目录。对于新运行，它会创建 `.local/optimize/`，存放契约草案以及状态、作业与派生图表目录；同时将 `/.local` 添加到工作目录的 `.gitignore`，并创建 `artifacts/`（含 `.gitkeep`）、`benchmark/`（含 `benchmark/kernels/`）与 `figures/`，用于存放整理后的脚本与发布产出。`init` 还会向工作目录的 `.gitignore` 添加 `/artifacts/**/*.py` 与 `/figures/**/*.json`，而发布命令仍会写出完整产物包以便本地校验。传入 `--apply` 可冻结已填写完毕的契约。

其他子命令按顺序解析工作目录：`--work-dir`、`$FLAGMEGA_OPT_WORK_DIR`、项目指针（若存在），或包含 `.local/optimize/task.yaml` 的最近祖先目录。JSON 输出采用 `flagmega.optimize.cli/v1` 外壳。修改运行状态的命令会在末尾给出下一步动作。

默认情况下，`opt dispatch` 为 Codex 使用高推理强度（`--effort high`）。派发的 Codex 作业在无沙箱模式（`danger-full-access`）下以工作进程权限运行，可通过 `FLAGMEGA_CODEX_SANDBOX` 覆盖该模式。

| 子命令 | 用途 |
| --- | --- |
| `init [--answers JSON\|@FILE] [--apply] [--force]` | 创建工作目录布局、起草带 `ASK` 字段的任务契约，或冻结已回答的契约。`--force` 用于重写草案。 |
| `brief [--hook]` | 显示当前阶段、关键数值与唯一的下一步动作（`--hook`：无活跃运行时保持静默）。 |
| `status`、`devices` | 显示运行状态摘要；以及 GPU 列表、租约状态和与任务设备匹配的情况。 |
| `measure --kind K --run V --run V ...` | 记录一项测量，其数值为各次运行结果的统计值。已验证的测量需引用已成功的作业（`--job`），该作业的 `runs.json` 保存了这些运行记录。可用 `--runs-document` 按相对于作业目录的路径引用其他计时 JSON 文件。 |
| `start` | 通过基线门禁并进入阶段 1。 |
| `loop start\|advance --to S\|attempt --kernel K\|replan\|artifact --path P\|close` | 驱动大循环。`artifact` 会校验 artifact、检查编译器泛化能力，并记录摘要与门禁汇总。 |
| `profile capture --artifact D --input F [--input F ...] [--device DEVICE]`、`profile --file F --job J` | 在作业内采集由工具托管的 profile，并为本轮循环记录校验后的文档。按运行时 `prepare` 槽位顺序为每个槽位传一个 `--input`，或将全部输入打包在单个 dict/tuple `.pt` 文件中传入。采集同时会写出 `graph-trace.json`，记录单个 decode step 每个 program 边界的设备事件计时。使用 `--no-graph` 可省略该跟踪。进入 GRAPH_PLAN 前，PROFILE 阶段必须具备该跟踪。 |
| `kernel trace --kernel K --artifact D --input F [--input F ...] [--program P] [--device DEVICE]` | 在派发作业内将单个 decode step 中 kernel `K` 对应 program 的设备事件计时写入 `kernel-trace.json`。`--program` 默认取自计划中的 `covers`。输入绑定方式与 `profile capture` 相同。作业成功后应记录该跟踪。 |
| `kernel record --file F --job J` | 在作业 `J` 成功后固定 `kernel trace` 写出的跟踪文件，并将其绑定至 artifact。拆分后的 program 名称会按计划中的 program 前缀匹配（例如 `flagmega_main` 匹配 `flagmega_main_program_2_gemv_0`）。每个被接受的 kernel 在进入 INTEGRATE 前都必须具备跟踪记录；仅用户回复可予以豁免（`unblock --waive-trace K`）。 |
| `analyze [--artifact D] [--ttgir-evidence D]` | 对本轮循环拟交付的 artifact 运行阶段 1 冻结的规则包，将结果写入运行目录的 `analysis/<loop>/<subject>.{json,md}`，并记录发现（未指定时，`TTGIR` 取自 profile 的固定证据）。 |
| `plan --file F` | 记录本轮循环的图优化计划，并对每条未决发现给出 `fix` 或 `accept` 处置（附理由）。 |
| `gate --stage S [--record]`、`decide` | 在不修改运行状态的前提下评估门禁或循环决策。 |
| `dispatch --kind codex\|command ... [--resume-job ID]`、`wait [--any] [--job ID ...] [--with-brief]` | 启动带可选 GPU 租约的后台分离作业，或阻塞等待作业完成。 |
| `job summary ID` | 读取有界回执，包含状态、结果摘要、Codex 线程 ID 及记录的 token 用量。 |
| `schema plan\|result\|profile\|task\|kernel-trace` | 展示精简的 JSON 骨架及其约束条件。 |
| `validate --kind plan\|result --file PATH` | 校验文档格式。存在活跃运行时，还会对照当前状态空跑检查计划覆盖度与发现处置。result 字段超过 16 KiB 会产生告警。 |
| `context-pack --role graph-expert\|kernel-expert\|executor [--kernel NAME] [--artifact DIR] [--cache-dir DIR] [--output FILE]` | 生成运行快照，包含循环历史、热点、未决发现、可选的 cubin 事实与 kernel 源码指针，以及对应角色的输出 schema。 |
| `eval --artifact DIR [--gates LIST] [--cache-dir DIR] [--numerics-cmd CMD] [--bench-cmd CMD] [--log-dir DIR] [--continue-on-error]` | 运行所选的构建后检查，并为每个门禁返回紧凑回执。 |
| `scale --max-parallel-jobs N --reason R` | 调整并行度上限，并将原因记录到事件日志。 |
| `worktree prepare [--slots N] [--sync-dirty]` | 准备分离的 `slot-N` 工作树；可选同步 `src/` 与 `tests/` 中未提交的修改。 |
| `block`、`unblock`、`waive` | 向用户提问并暂停计时；记录用户回复（可选使用 `--waive-finding FP=REASON` 豁免发现，或 `--waive-trace K` 豁免已接受 kernel 的泳道图）；豁免具名失败检查项。 |
| `verify-measurement --id I --status S` | 提升或质疑某项测量（在阻塞状态下也可执行）。 |
| `figures collect\|render\|publish [--clean]` | 从状态派生图表与仪表盘（`history`、`comparison`、`operator-latency`、`graph-trace`、`kernel-*`、`kernel-swimlane-*`），渲染单个数据源，或向 `DIR/figures/` 发布干净自包含的图表包。可用 `publish --output DIR` 覆盖目标目录，或用 `--no-clean` 保留既有文件。 |
| `artifact publish [--artifact D] [--subdir S] [--stage-checkpoint STAGE=PATH] [--supersedes-artifact-sha256 SHA256]` | 将轻量、可审阅的 IR/TIR checkpoint 与 `generated_kernels.py`（不含二进制权重 `.bin`、`.gitkeep` 或 `__pycache__`）导出到 `DIR/artifacts/`，并在 `published.json` 中用 SHA-256 固定每个导出文件。可选的 supersedes 摘要必须匹配同一条目的先前 artifact 摘要或其已验证的历史摘要。发布过程会检查先前导出的 kernel 文件是否与其记录的 SHA-256 及新 kernel 字节一致，然后与历史 artifact 摘要一并记录 `supersedes_kernels_sha256`。 |
| `finish --reason R`、`report --file F` | 应用户要求结束运行；记录最终报告，刷新派生与发布图表，并校验内嵌的 `figures/*.svg` 链接。 |
| `check --action A` | 对照当前状态空跑检查某项操作。被拒绝时会列出全部缺失前置条件及对应记录命令。 |

`dispatch --resume-job ID` 使用 `done.json` 或作业日志中的线程 ID 续接既有 Codex 会话，默认沿用之前的工作树、模型与推理强度，可通过 `--worktree`、`--model` 或 `--effort` 覆盖，并像新作业一样通过 `--prompt` 或 `--prompt-file` 提供续接提示。`wait --with-brief` 在作业结束时一并返回 `job_summaries` 与运行 `brief`，其中 `brief` 指明下一步动作。

`context-pack` 默认打印 Markdown；加上 `--json` 后，外壳包含 `context_pack` 字段；`--output` 用于保存 Markdown 或 JSON 负载。省略 `--artifact` 时，会优先使用当前循环的 artifact，或在可用时使用已记录的最佳 artifact。

`eval` 按 `verify,lint,generalization,cubin,numerics,bench` 顺序运行所选门禁。默认包含前三项以及所有提供了对应输入标志的可选门禁。`cubin` 需要 `--cache-dir`。`numerics` 与 `bench` 门禁会在工作目录（若不在运行中则为当前目录）执行传入的 shell 命令；非零退出码或 JSON 中显式返回 `ok: false` / `pass: false` 均判定为失败。`--log-dir` 为每个子进程分别保存完整的 stdout 与 stderr 日志。默认遇到首个失败门禁即停止；加上 `--continue-on-error` 则运行全部所选门禁。全部通过时退出码为 0，artifact 校验失败为 50，其他门禁失败为 1。`eval` 不会修改运行状态。

对于 `opt profile capture` 与 `opt kernel trace`，Ascend 任务的 `--device` 默认为 `npu:0`，其余任务默认为 `cuda:0`。图与 kernel 跟踪在 Ascend 上使用 NPU event，在 GPU 上使用 CUDA event。当未采集到设备行，或设备行总耗时低于“profile 中位步耗 × 步数”的 5% 时，profile capture 会禁用设备图回放重试原生 profiler；若归因占比仍然偏低，则回退至逐 launch 设备事件计时，且两个计时窗口使用相同的执行模式。在 Ascend 上，优先使用 CANN profiler，不可用时回退至逐 launch NPU event。

在会生成 TTGIR 的 GPU 目标上，profile capture 会为已编译 program 收集 TTGIR；可在这些目标上使用 `--no-ttgir` 跳过收集。在 Ascend 上会自动省略 TTGIR。

`flagmega opt gate --stage done` 与 `flagmega opt brief` 要求当前的 `artifact_sha256` 与已测得的最佳构建一致。归档校验可通过 `verify_published(..., allow_superseded=True)` 选择启用历史匹配；所存历史 kernel 哈希必须与当前导出生成的 kernel 的 SHA-256 一致。

`opt loop artifact` 会运行源码卫生扫描，并在 CPU 上为 SM90 与 SM120 分别编译两个合成投影形状。泛化检查失败会返回退出码 10。记录的泛化检查在两个优化阶段均不可豁免。

在派发作业中通过 `compile`、`resume` 或 `replay` 构建的可执行产物，会将所到达的布局、分布、融合与同步 TIR checkpoint 保存至 `$FLAGMEGA_JOB_DIR/ir/`，路径遵循[编译器输出状态](stages.zh-CN.md)。manifest 记录 artifact 摘要以及每个边界的阶段、方言、语义哈希和 `final.py` 及其 `.il` 或 `.script` 伴随文件的相对文件名。同一作业中的后续捕获会写入各自独立的 `ir-*` 目录。`opt loop artifact` 与 `opt analyze` 在可用时均会报告匹配的 manifest。捕获仅写出 IR 与证据 manifest。

在构建命令上使用 `--dump-stages all` 可保存输入及所到达的每一个边界；使用 `--dump-stages distribute,bufferized_tir` 可要求保留这两个边界；使用 `--dump-stages none` 可禁用捕获。恢复执行的构建可以捕获其起始 checkpoint 以及此后运行的各个阶段。

阶段迁移、循环决策与最终报告均受证据门禁约束：被拒绝时返回 `optimize_evidence_missing`（退出码 1），并附带完整的需求清单，使编排器一次即可获知全部待补录项。

退出码：0 成功，1 被状态机拒绝，10 任务或输入无效，30 需要用户做决策，40 图表校验失败，50 artifact 校验失败，60 作业或资源失败。

## serve

```sh
flagmega serve [MODEL] [--name ALIAS] [--checkpoint DIR]
  [--host ADDR] [--port PORT]
  [--hardware SKU | auto] [--device DEV | auto]
  [--hub auto|huggingface|modelscope|local] [--revision REV] [--token TOKEN]
  [--models-dir DIR] [-c CTX] [--cuda-graph | --no-cuda-graph]
  [--speculative-decoding | --no-speculative-decoding]
  [--fast-load] [--warmups N] [--keep-alive DURATION] [--max-loaded-models N]
  [--preload | --no-preload] [--auto-pull]
  [--pull-only | --list-models | --remove-model NAME | --show-hardware] [--json]
```

启动一个基于已校验 FlagMega 可执行 artifact、兼容 Ollama 的 HTTP 服务（默认监听 `127.0.0.1:11434`）。当 `MODEL` 为 Hugging Face 仓库（`owner/repo`、`owner/repo:dtype`、`hf://owner/repo`、`https://huggingface.co/owner/repo`）或 ModelScope 仓库（`ms://owner/repo`、`https://modelscope.cn/models/owner/repo`）时，`flagmega serve` 会从索引分支读取 `flagmega-hub.json`（`flagmega.hub-index/v1`），探测精确的加速卡型号（或使用显式 `--hardware`，如 `nvidia-rtx5060ti`、`nvidia-h800-sxm` 或 `amd-r9700`），仅下载匹配的变体分支（根目录含 `artifact.json`）与 tokenizer 文件，校验 artifact 的所有 section 与 manifest，并将其缓存至 `--models-dir`（默认为 `~/.cache/flagmega/models`）。仅包含架构名的值（如 `nvidia-sm120`）会被拒绝，因为 FlagMega artifact 是按具体加速卡型号特化编译的。

当已校验 artifact 声明了 provider 且启用了 CUDA Graph 时，符合条件的贪婪解码请求会自动启用投机解码。打包的 DFlash2 要求 `temperature=0`。使用 `--no-speculative-decoding` 可切回标准贪婪解码。

支持的 HTTP 端点包括 Ollama 风格的 `/`、`/api/version`、`/api/tags`、`/api/ps`、`/api/show`、`/api/pull`、`/api/delete`、`/api/generate`、`/api/chat`，以及 `/api/hardware` 和兼容 OpenAI 的 `/v1/models`、`/v1/chat/completions`、`/v1/completions`。Hub 仓库布局详情参见[推理服务](../guides/serving.zh-CN.md)。

<a id="examples"></a>
## 示例

```sh
# Inspect a checkpoint
flagmega verify imported.py --expect-stage imported --json

# Stop before distribution commits
flagmega compile --model "$CHECKPOINT" --full-model --bucket decode \
  --target nvidia-sm120 --stop-after distribute --output "$WORK/candidates"

# Apply a selection and continue
flagmega stage distribute --input "$WORK/candidates/ir/final.py" \
  --target nvidia-sm120 --decisions "$WORK/selection.json" --output "$WORK/distributed.py"
flagmega resume --input "$WORK/distributed.py" --checkpoint "$CHECKPOINT" \
  --target nvidia-sm120 --emit-executable --output "$WORK/artifact"
flagmega artifact verify "$WORK/artifact"

# Run two steps, reusing one input tensor
flagmega artifact run "$WORK/artifact" --input step.pt --steps 2 --output out.pt
```

<a id="next"></a>
## 下一步

- [编译阶段](stages.zh-CN.md) — `stage` 与 `--stop-after` 接受的阶段名称。
- [Artifact 格式](artifact-format.zh-CN.md) — `artifact verify` 的校验内容。
- [环境变量](environment.zh-CN.md) — 影响安装与测试的环境变量。
