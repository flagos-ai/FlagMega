# Qwen4-35B-A3B W4A16 的 FlagMega Prefill 与 Decode

2026-12-21，开发验证版。基于 [FlagMega PR #31](https://github.com/flagos-ai/FlagMega/pull/31) 的 `fd7346dcc465cb560fbe397ccd7e7a079e82e5fa`，分支 `mr100-qwen4-native31`。推理入口为 `run.py`，调用 FlagMega 的 `TextGenerationEngine`、`ArtifactBackend` 和 `HostStagedMultiBucketRuntime`。前端不需要 llama.cpp、ggml-flagos 或 vLLM。当前一次处理一个文本请求。

## 可以复现到哪一步

| 检查 | 本地结果 | 适用范围 |
|---|---|---|
| 随机权重分块与逐 token 参考执行 | 通过 | 两层、隐藏维 256、4 个路由专家，检查块长 2、4、6、9，覆盖跨块状态和重置 |
| 宽维度编译 | 通过 | 两层、隐藏维 2048、HC 4、GDN 32 个值头、QSA 16 个查询头及 Top-2048、8 个路由专家、词表 256。合成权重只验证结构 |
| 两份 bufferized TIR 与完整产物校验 | 通过 | 两种样例均通过。宽维度样例共享只读镜像 247032064 字节，Prefill 工作区 1401946112 字节 |
| MR100 完整 40 层模型 | 待验证 | 尚无 GPU JIT、图捕获、端到端精度、峰值显存或吞吐结论 |

本次编译使用 PR 自带的天数目标 `iluvatar-bi-v150`。这是后端移植检查，尚未证明其运行时对 MR100 的兼容性。默认硬件校验仍生效。不要绕过设备、显存、协作启动或同步检查。已生成的测试产物只用于开发检查，不可用作模型交付。

## 实际测试范围

- 两层随机权重的 10 项专项测试通过。输入 257 token 时对照块长 64 和 127，输入 2049 token 时对照块长 2048 和 511。两组在生成 4 个 token 后都得到相同的输出 ID，末端 logits 最大绝对差为 0，KV 和索引缓存长度分别为 260 和 2052。这里的比较基准是同一小模型的不同分块方式。
- 另一次扩展回归在新增上述两条跨页测试前完成，376 项通过、1 项跳过、5 项失败。失败集中在 Triton 模块导入、生成代码加载、连续批处理，均报告本地缺少 `triton`。这些计数有重叠，不应相加。
- 宽维度双阶段产物包含 3 个 Decode 程序和 11 个 Prefill 程序。程序文件通过 Python 语法检查，额外检查了 GDN 与 MoE 循环上界、KV 增量、QSA 按行寻址。程序数不等于 GPU 启动次数。
- 待实机重点检查共享权重显存、QSA 首次触发 Top-K 排序的边界、GDN 跨行同步、异常退出和温度。未验证 B2 或对 vLLM-FL 的性能增益。

## 改动及限制

- 复用 PR 的单 token Decode 和多 token Prefill 分桶。前者声明 CUDA Graph，后者动态处理 2 到 2048 token。输入较长时由运行时切块，最后只余 1 token 时走 Decode。两阶段共用只读权重和一套请求状态。
- 输入取自 [FlagRelease/Qwen4-35B-A3B-W4A16-iluvatar-FlagOS](https://modelscope.cn/models/FlagRelease/Qwen4-35B-A3B-W4A16-iluvatar-FlagOS) 之前转换的 R38 GGUF。要求 qwen4exp 元数据，路由和共享专家为对称 G32 Q4_0，激活、KV 和 ngram 表为 BF16。GGUF 在这里只是文件格式。原始压缩 safetensors 目录不能直接传给这套入口。
- ngram 表保留在主机，按请求取行。批量读取与逐行查询已经逐元素核对，包含 EOS 边界。CPU 参考执行限制在小型两层测试上，GPU 入口不回落到参考执行。
- 共享专家单列门控使用点积，避免编译时填充后丢失输入。Prefill 与 Decode 独立优化后统一常量布局，避免在共享权重上只为 Decode 重排。修正了动态末行切片、最后一块实际长度、KV 指针推进、跨行 GDN 状态及 QSA 因果位置。
- 复用并适配了 FlagMega 的 Triton 模板。GDN 仍按行递推，稀疏专家 GPU 代码仍走 SIMT。按专家分组解包的优化只在参考求值器中。上述改动没有引入手写 CUDA C、ixFormer、低精度激活或新的环境变量。
- 生产目标为单卡 x86 MR100 与 CoreX 5.0.0。现有实测来自本地 macOS，Python 3.12、PyTorch 2.10.0。当前主机没有运行天数 FlagTree/Triton。不能据此与 vLLM-FL 的历史结果计算加速比。

## 本地验证

从本仓库根目录运行，开发环境需要 PyTorch、gguf、pytest 和项目依赖。宽维度测试会生成约 232 MiB 的临时 GGUF，并编译、校验两个阶段。无需外部模型或远程服务。

```bash
python -m pytest -q tests/importer/test_qwen4_w4a16.py tests/integration/qwen4/test_corex_prefill.py
```

复现一次随机权重参考执行。种子 21 的 9 个输入按 4、4、1 分块。示例观察到末尾 logits 最大绝对差为 0，输出 ID 为 97、222、106、176。首个输出取自 Prefill，接下来执行 3 次 Decode。生成的最后一个 token 尚未写入 KV，故已消费长度是 12。

```bash
EXAMPLE=examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16
FIXTURE=$(mktemp -d)
python - "$FIXTURE" <<'PY'
from pathlib import Path
import sys
from tests.integration.qwen4.gguf_fixture import build_split_checkpoint
build_split_checkpoint(Path(sys.argv[1]), random_seed=21, w4a16=True, stem="Qwen4-W4A16")
PY
python "$EXAMPLE/run.py" --fixture-cpu "$FIXTURE/Qwen4-W4A16-00001-of-00003.gguf" \
    --ids '[13,2,0,33,42,7,16,17,8]' --max-new-tokens 4 --ignore-eos --check-prefill
```

## 待实机验证的运行步骤

在已确认健康、独占的单张 MR100 上，先核实 CoreX 和 FlagTree 的版本、设备兼容性及可用内存。保持该环境已有的 PyTorch 与 FlagTree。使用本工作树安装 FlagMega 与 GGUF 读取依赖，文本输入另需匹配的本地 Transformers tokenizer。请勿使用出现未纠正 ECC 错误的卡。以下命令以本仓库为工作目录，模型、分词器和空的产物目录由调用者指定。

```bash
set -eu
: "${GPU:?select a healthy idle MR100}"
: "${MODEL:?path to the converted W4A16 model.gguf}"
: "${TOKENIZER:?path to the original local tokenizer and config}"
: "${ARTIFACT:?new output directory on persistent storage}"
export CUDA_VISIBLE_DEVICES="$GPU"
EXAMPLE=examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16
flagmega compile --model "$MODEL" --full-model --buckets 1,2-2048 \
    --target iluvatar-bi-v150 --emit-executable --no-rdata-cache --output "$ARTIFACT" --json
for phase in decode prefill; do
    flagmega verify "$ARTIFACT/buckets/$phase/ir/final.py" \
        --expect-stage bufferized_tir --expect-dialect bufferized_tir --json
done
flagmega artifact verify "$ARTIFACT" --json
python "$EXAMPLE/run.py" --artifact "$ARTIFACT" --tokenizer "$TOKENIZER" \
    --prompt '中国的首都是哪里？' --max-new-tokens 16 --check-prefill
```

`--check-prefill` 在计时前用同一个产物分别跑分块输入和逐 token 输入，检查末端位置、有限值、贪心首 token 和 logits（rtol 0.01，atol 0.003），然后重置请求。参考结果只能说明两条执行路径的一致性，模型精度还需和已验证的 W4A16 参考输出对拍。

先验证短提示和分块边界 2047、2048、2049、2050。4K 输入加 1K 输出需要至少 5120 的上下文容量，编译前可使用 PR 已有的 `FLAGMEGA_QWEN4_MAX_CONTEXT=5120`。分块上限与总上下文容量是两个独立参数。计时前关闭对拍，固定相同 token ID、长度、EOS 策略和预热条件，分别报告 TTFT、Prefill、Decode 与端到端输出吞吐。多请求合批及 CUDA Graph 回放稳定性仍待单独测试。
