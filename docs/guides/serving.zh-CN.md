# 服务部署（Serving）

> English: [`serving.md`](serving.md)

FlagMega 可直接服务全词表文本 decoder artifact——既支持内置自动硬件匹配下载（支持 Hugging Face、ModelScope 或直链 URL）的 Ollama 兼容 HTTP 服务器（`flagmega serve`），也支持独立的交互式对话 CLI（`python -m flagmega.serving.chat_cli`）。多桶（multi-bucket）`flagmega.artifact/v3` 可执行产物支持分块 prefill（chunked prefill）、单 token CUDA Graph decode 以及连续批处理（continuous batching）。旧版单 token artifact 仍可通过已编译的因果 token 扫描（causal token scan）处理 prompt。

## Ollama 兼容 HTTP 服务（`flagmega serve`）

启动服务（默认监听 `http://127.0.0.1:11434`）并自动检测硬件：

```sh
# Inspect detected hardware model and FlagMega target
flagmega serve --show-hardware --json

# Pull a hardware-matched artifact from Hugging Face and serve it
flagmega serve flagos/Qwen4-35B-A3B-FlagMega

# Pull from a full Hugging Face or ModelScope URL, or specify an exact card model explicitly
flagmega serve https://huggingface.co/flagos/Qwen4-35B-A3B-FlagMega --hardware nvidia-rtx5060ti
flagmega serve https://modelscope.cn/models/flagos/Qwen4-35B-A3B-FlagMega --hardware amd-r9700

# Serve an already-compiled local artifact directory
flagmega serve "$ARTIFACT" --checkpoint "$CHECKPOINT" --name my-model

# Start an empty server and pull models dynamically via /api/pull
flagmega serve --host 0.0.0.0 --port 11434
```

可使用 Ollama（`/api/chat`、`/api/generate`）、OpenAI（`/v1/chat/completions`）或 Anthropic Messages（`/v1/messages`、`/v1/messages/count_tokens`）API 请求服务——三套接口均支持结构化工具调用（`tools`、`tool_use` / `tool_calls`、`tool_result`）以及分离的思考/推理内容输出：

```sh
curl http://127.0.0.1:11434/api/pull -d '{"model": "FlagRelease/Qwen4-35B-A3B-FlagMega"}'
curl http://127.0.0.1:11434/api/tags
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "FlagRelease/Qwen4-35B-A3B-FlagMega",
  "messages": [{"role": "user", "content": "Explain paged attention in one sentence."}],
  "stream": false
}'
```

### 接入 Claude Code（`/v1/messages`）

先用支持工具调用的模型启动 `flagmega serve`，再将 Claude Code 指向本地服务：

```sh
# Terminal 1: start FlagMega server
flagmega serve FlagRelease/Qwen4-35B-A3B-FlagMega --fast-load

# Terminal 2: launch Claude Code against FlagMega
ANTHROPIC_BASE_URL=http://127.0.0.1:11434 \
ANTHROPIC_API_KEY=local \
ANTHROPIC_MODEL=FlagRelease/Qwen4-35B-A3B-FlagMega \
claude
```

当 Claude Code 使用 Anthropic 模型名（如 `claude-haiku-*`）发起后台请求时，`/v1/messages` 和 `/v1/messages/count_tokens` 会自动回退到当前正在服务的模型。上下文溢出时会返回结构化的 HTTP 400 错误（绝不静默截断对话历史），使 Claude Code 等客户端能够正常触发自身的上下文压缩机制。

### 投机解码（Speculative decoding）

使用 [`--dflash2-checkpoint`](../reference/cli.zh-CN.md#artifact-export-serve) 导出的 SM120 bundle 包含 drafter、其词表以及目标模型的 BF16 LM head。`flagmega serve` 要求对此类 bundle 使用 `temperature=0`，并对落在验证窗口内的请求启用内置 provider；该功能同时兼容流式输出与工具调用。Draft kernel 在服务宿主机上通过 FlagTree/Triton 运行。如需关闭投机解码、改用标准贪心解码服务该 bundle，可传入 `--no-speculative-decoding`。已加载模型会在 `/api/show` 中上报 `flagmega.speculative_decoding` 与 `flagmega.speculative_requests`。当触发投机解码时，Ollama 响应会回报具体方法以及草稿（drafted）和接受（accepted）的 token 数量。

### 复用对话前缀

宿主机分阶段（host-staged）多桶运行时在后端指定了必需 chunk 大小时会直接采用该大小。动态后端会先按 artifact 的最大 prefill 大小切分完整块，随后依次使用半块以及最多 2,048 和 512 token 的短分块来匹配剩余部分。服务端会为每个块大小保留最近一次 checkpoint。命中前缀的请求会保留对应的 KV 页，并恢复其循环状态与 draft 状态。当更长的请求补齐了此前被拆分为更小分块的整块时，prefill 会从该块起点恢复。冷启动与命中缓存的请求采用完全一致的边界划分；前缀不匹配或解码模式变化则会重新执行干净的 prefill。

Ollama 响应会报告 `cached_prompt_tokens` 与 `prefill_token_count`；Anthropic 的 usage 字段则将复用的 token 记为 `cache_read_input_tokens`，将新求值的 token 记为 `input_tokens`。

### Hub 仓库布局（按变体分分支）

Hugging Face 或 ModelScope 仓库采用“按变体分分支（branch-per-variant）”的布局发布预编译 FlagMega artifact：

- **索引分支（Hugging Face 为 `main`，ModelScope 为 `master`）**：存放 `README.md`（模型卡片及硬件/精度矩阵）、`flagmega-hub.json`（`flagmega.hub-index/v1`），以及可选的共享 `tokenizer/` 目录。
- **变体分支（每个 `<card-model>-<dtype>` 对应一个分支）**：每个分支根目录直接存放 `artifact.json`，以及对应的已编译 kernel、ABI 文件和打包权重（`assets/rdata.bin`）。

```json
{
  "schema": "flagmega.hub-index/v1",
  "model": "Qwen4-35B-A3B",
  "default_tokenizer_path": "tokenizer",
  "tokenizer_repo": "Qwen/Qwen4-35B-A3B",
  "variants": [
    {
      "id": "nvidia-rtx5060ti-nvfp4",
      "hardware": ["nvidia-rtx5060ti"],
      "target": "nvidia-sm120",
      "quantization": "nvfp4",
      "revision": "nvidia-rtx5060ti-nvfp4",
      "min_vram_gb": 16,
      "backend": "triton"
    },
    {
      "id": "nvidia-rtx5060ti-iq4_xs",
      "hardware": ["nvidia-rtx5060ti"],
      "target": "nvidia-sm120",
      "quantization": "iq4_xs",
      "revision": "nvidia-rtx5060ti-iq4_xs",
      "min_vram_gb": 16,
      "backend": "triton"
    },
    {
      "id": "nvidia-h800-sxm-bf16",
      "hardware": ["nvidia-h800-sxm"],
      "target": "nvidia-sm90",
      "quantization": "bf16",
      "revision": "nvidia-h800-sxm-bf16",
      "min_vram_gb": 80,
      "backend": "triton"
    },
    {
      "id": "amd-ryzen-ai-max-395-int4-gs32",
      "hardware": ["amd-ryzen-ai-max-395"],
      "target": "amd-gfx1151",
      "quantization": "int4-gs32",
      "revision": "amd-ryzen-ai-max-395-int4-gs32",
      "min_vram_gb": 48,
      "backend": "cpp"
    },
    {
      "id": "qualcomm-x2-elite-extreme-q4_k_m",
      "hardware": ["qualcomm-x2-elite-extreme"],
      "target": "hexagon-v81",
      "quantization": "q4_k_m",
      "revision": "qualcomm-x2-elite-extreme-q4_k_m",
      "min_vram_gb": 48,
      "backend": "hexagon-ggml"
    },
    {
      "id": "spacemit-k3-q4-k-m",
      "hardware": ["spacemit-k3"],
      "target": "spacemit-k3",
      "quantization": "q4_k_m",
      "revision": "spacemit-k3-q4-k-m",
      "min_vram_gb": 32,
      "backend": "cpp"
    }
  ]
}
```

同一型号显卡存在多种数据类型时，应将推荐的默认版本排在最前；用户可通过 `:quantization` 指定其他数据类型（例如 `flagmega serve FlagRelease/Qwen4-35B-A3B-FlagMega:iq4_xs`）。客户端仅下载匹配的变体分支与 tokenizer 文件，且每个下载的 artifact 在注册到本地存储（`~/.cache/flagmega/models` 或 `FLAGMEGA_MODELS_DIR`）之前，都会校验其 manifest、显卡型号与全部 section 摘要。

### 发布最小化预编译服务产物（无 Triton 依赖）

使用 `flagmega artifact publish` 可以将直接启动的 `.cubin` 二进制预编译为双文件 `assets/cubins/` bundle，将 `assets/sources/` 烘焙为单个扁平稠密的 `assets/rdata.bin`，剥离所有仅编译期需要的文件（`programs/*.py`、`buckets/*/ir/`、`*_abi.json`、`assets/sources/`），校验全部文件的 SHA-256，并将最小化的 `flagmega.serve-artifact/v1` 二进制包推送到 Hugging Face 变体分支（默认为私有仓库）。终端用户可直接通过 `libcuda.so.1` 运行 `flagmega serve`，无需 Triton 依赖，也无冷启动 JIT 编译开销：

```sh
flagmega artifact publish /path/to/compiled-artifact \
  --repo FlagRelease/Qwen4-35B-A3B-FlagMega \
  --hardware nvidia-rtx5060ti \
  --quantization nvfp4 \
  --checkpoint /path/to/tokenizer-checkpoint \
  --private
```

发布流程在暂存导出前会核对 artifact 声明的量化格式与 `--quantization` 是否一致。MR100 G32 示例使用 W4A16 权重（包括其路由输出采用 BF16 的场景）。请通过 serving 导出发布默认的 direct-cubin bundle；可选的 MMA 库仅限于该示例本地使用。

对于 AMD Ryzen AI Max+ 395（`amd-gfx1151`，C++ HIP 后端），可将固定 token 数的 prefill 分块与 decode 程序去重合并为共享 `assets/rdata_leading.bin` 的单个多程序 `flagmega.serve-artifact/v1` bundle，再发布到 `amd-ryzen-ai-max-395-int4-gs32`：

```sh
flagmega artifact export-serve /path/to/s1 \
  --prefill-artifact /path/to/s256 \
  --prefill-artifact /path/to/s1024 \
  --prefill-artifact /path/to/s4096 \
  --output /path/to/serve-bundle

flagmega artifact publish /path/to/serve-bundle \
  --repo FlagRelease/Qwen4-35B-A3B-FlagMega \
  --hardware amd-ryzen-ai-max-395 \
  --quantization int4-gs32 \
  --checkpoint /path/to/amd-qwen4-onnx-checkpoint \
  --min-vram-gb 48
```

对于 Qualcomm Snapdragon X2 Elite Extreme（Hexagon v81，Windows 11 ARM64），可将解包后的 `ggml-flagos` Hexagon 运行时 bundle 导出为 `flagmega.hexagon-ggml-serve/v1` artifact，并发布到对应变体分支（`qualcomm-x2-elite-extreme-q4_k_m`）：

```sh
flagmega artifact export-serve /path/to/unpacked-hexagon-runtime \
  --output /path/to/hexagon-serve-artifact \
  --hardware qualcomm-x2-elite-extreme \
  --quantization q4_k_m \
  --gguf /path/to/Qwen4-35B-A3B-Q4_K_M.gguf

flagmega artifact publish /path/to/hexagon-serve-artifact \
  --repo FlagRelease/Qwen4-35B-A3B-FlagMega \
  --hardware qualcomm-x2-elite-extreme \
  --quantization q4_k_m \
  --branch qualcomm-x2-elite-extreme-q4_k_m \
  --min-vram-gb 48
```

对于 SpacemiT K3（`spacemit-k3`，原生 RISC-V C++/FTT 后端，基于 4 KiB 对齐的 `assets/rdata.bin` 与 NVMe 暂存的 `assets/host_tables/*.bin` 支持 64K 上下文），可直接导出并发布双桶 `flagmega.serve-artifact/v1` bundle 到 `spacemit-k3-q4-k-m`，然后在开发板上无需额外参数直接启动服务：

```sh
flagmega artifact publish /path/to/k3-compiled-artifact \
  --repo FlagRelease/Qwen4-35B-A3B-FlagMega \
  --hardware spacemit-k3 \
  --quantization q4_k_m \
  --device cpu \
  --min-vram-gb 32

# On SpacemiT K3:
flagmega serve FlagRelease/Qwen4-35B-A3B-FlagMega
```

## 交互式对话 CLI

```sh
python -m flagmega.serving.chat_cli \
  --artifact "$ARTIFACT" \
  --checkpoint "$CHECKPOINT" \
  --n-predict 128 \
  --metrics-file .local/chat.jsonl
```

使用以下命令为 RTX 5060 Ti 编译并校验一个多桶可执行产物：

```sh
flagmega compile --model "$CHECKPOINT" --full-model --target nvidia-sm120 \
  --buckets 1,2-16,17-64 --max-num-seqs 8 --emit-executable --output "$ARTIFACT"
flagmega artifact verify "$ARTIFACT"
```

使用上述区间后，对话 CLI 会以最大 64 token 的分块消化 prompt，运行时会将每个实际分块长度分发到匹配的 bucket。一个 20-token 的 prompt 会命中 `[17, 64]` 并选择 1 行 logit 输出；随后的每一步 decode 在 CUDA 上都会走 `[1, 1]` CUDA Graph bucket。纯注意力模型在下一轮对话中会精确复用已缓存的前缀并仅 prefill 新增后缀；宿主机分阶段多桶模型也可以复用匹配的 prompt checkpoint；未命中状态的混合架构模型则会重放 prompt。如需编译单 token artifact，请使用 `--bucket decode`。

## 常用参数

| 参数 | 含义 |
| --- | --- |
| `--artifact PATH` | 已编译的 artifact 目录。 |
| `--checkpoint PATH` | 提供 tokenizer/config 文件的 checkpoint 路径。 |
| `--n-predict N` | 最多生成的 token 数。 |
| `--prompt TEXT` | 用该 prompt 执行单轮对话后退出（除非同时指定 `--interactive`）。 |
| `--interactive` | 首轮对话结束后保持交互模式。 |
| `--metrics-file PATH` | 将每次响应的指标以 JSONL 格式追加写入该文件。 |
| `--no-cuda-graph` | 使用 eager 模式而非 CUDA Graph 执行（默认开启 CUDA Graph）。 |

采样行为遵循 llama.cpp CLI 约定：默认贪心采样，或使用带种子的 temperature/top-k/top-p 配置。支持 EOS 处理与显式上下文上限。**不存在隐式历史截断或上下文滑动窗口**；当上下文填满时，运行会直接停止，而不是静默改写你的对话。

## 交互模式

| 命令 | 作用 |
| --- | --- |
| `/reset` | 清空当前对话状态。 |
| `/stats` | 打印当前会话统计信息。 |
| `/help` | 显示命令列表。 |
| `/exit` | 退出会话。 |

多行输入可在行尾加反斜杠（`\`）。系统提示词（system prompt）与 checkpoint 自带的对话模板均会被完整保留并应用。

```text
> /help
Commands: /reset, /stats, /help, /exit
Multiline input ends with \
> Explain paged attention in one paragraph.
...
```

## 指标记录

每次响应都可追加一条 JSONL 记录，包含以下分组：

| 分组 | 字段 |
| --- | --- |
| 准备阶段（Preparation） | 加载、JIT 与 graph 准备耗时 |
| Prompt | Prompt 求值耗时、缓存命中 token 数、首字延迟（TTFT） |
| Decode | 单 token 延迟的均值、中位数与 p95；decode 吞吐 |
| 总计（Total） | 总生成耗时与整体输出吞吐 |
| 上下文（Context） | 内存占用、artifact 与 serving 源标识 |

对比性能数据时有两条约定尤为重要：

- **Decode 计数不包含由 prefill 产出的第一个输出 token。** 它是 prefill 阶段的结果，而非 decode 步骤。
- **计入交互回调耗时；不计入人工输入等待与初始化耗时。**

指标文件采用 JSONL 格式，每次响应一行，因此可以在整个会话中持续追加，并直接分析而无需解析标准输出。

## 连续批处理（Continuous batching）

将 `ContinuousBatchEngine` 与已加载的 Ragged 文本运行时搭配使用，即可在单个宿主机循环中同时服务多条 token prompt。每一步优先打包 decode token，再把 prefill 分块填入剩余预算。运行时接收紧凑的 token 与序列元数据，仅对本步需要产出 token 的序列计算 logits。若整个批次全由中间 prefill 分块组成，则会选中一行 logit 以满足 artifact 的下界要求，并在之后丢弃该行。

```python
from flagmega.runtime import load
from flagmega.serving import ContinuousBatchEngine

with load(artifact_path, device="cuda:0") as runtime:
    engine = ContinuousBatchEngine(runtime, max_batched_tokens=64)
    first = engine.submit(first_prompt_ids, max_new_tokens=32, on_token=print)
    second = engine.submit(second_prompt_ids, max_new_tokens=16)
    results = engine.run_until_complete()
    print(results[first].token_ids, results[second].metrics)
```

`step()` 执行一个批次，并返回按请求 ID 索引的产出 token ID。你可以在步与步之间继续排队新请求，也可以调用 `generate_batch()` 对共享相同生成参数的一组 prompt 批量推理。回调函数为同步执行。设置 `chunk_size` 可将单步总 token 数限制在编译期 token 上限以下。

引擎在所有请求间共享一个 KV 池，并在模型包含循环层时共享一个循环状态池。纯注意力模型会复用完全匹配的整页 KV，仅对最后一个 prompt token 求值以生成 logits；循环模型则为每条活跃请求分配独立的状态槽位。`buckets_used` 统计分发次数，`prefix_cache_hits` 统计复用的页数。已完成的请求会释放其 KV 页与循环槽位；空间不足时会驱逐缓存页，`reset()` 则清空所有请求与前缀缓存。

## 一次稳妥的首次会话

```sh
ARTIFACT=.local/trials/full64/artifact
CHECKPOINT=/path/to/model

python -m flagmega.serving.chat_cli \
  --artifact "$ARTIFACT" --checkpoint "$CHECKPOINT" \
  --prompt "Write one sentence about compiler IRs." \
  --n-predict 32 --metrics-file .local/chat.jsonl

python -m json.tool .local/chat.jsonl | tail -40
```

先从短输出开始。32 个 token 的样本足以验证整条链路是否跑通，但不足以评估吞吐。如需给出性能结论，请遵循[性能基准测试](benchmarking.zh-CN.md)中的对齐评测方法。

## 下一步

- [性能基准测试](benchmarking.zh-CN.md) —— 避免自欺欺人的 decode 评测方法。
- [Artifact 产物](artifacts.zh-CN.md) —— 启动服务前先完成 artifact 校验。
- [示例 03](https://github.com/flagos-ai/FlagMega/blob/main/examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4/README.md) —— 带 MTP 的量化模型服务部署实例。
