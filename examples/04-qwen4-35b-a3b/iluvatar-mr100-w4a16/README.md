# Qwen4-35B-A3B W4A16 on Iluvatar MR100 (FlagMega Prefill & Decode)

You will build and run the full 40-layer Qwen4-35B-A3B W4A16 dual-bucket FlagMega artifact on a single **Iluvatar MR-V100 32 GiB (`iluvatar-bi-v150` / `ivcore11`)** GPU using **100% FlagMega Jinja2-generated operators** (zero hand-written standalone `.cu` sources added), supporting both single-sequence (`B=1`) and true batched CUDA-Graph (`B=2`) execution.

- **Time:** ~2 min to compile the 14 pure-Jinja MR100 libraries and `tuned.so` (reused in <1 s on subsequent runs via `build_inputs.json`), ~30 s to pack lossless compact W8A16 decode weights, and ~2–3 min per 4×(4096+1024) formal benchmark run.

## Prerequisites

- Follow the repository setup in [`CONTRIBUTING.md`](../../../CONTRIBUTING.md) and architecture rules in [`docs/design/00-architecture.md`](../../../docs/design/00-architecture.md).
- **Verified hardware & software stack:**
  - Single idle **Iluvatar MR-V100 32 GiB** (`0000:35:00.0`, `ivcore11`, CoreX 5.0.0 driver & SDK, zero ECC errors, temperature < 58 °C before launch)
  - PyTorch `2.10.0+corex.5.0.0`, FlagTree `0.7.1a2+iluvatar3.6` (Triton `3.6.0`), Clang `22.1.0` (`-x ivcore --cuda-gpu-arch=ivcore11`), Jinja2 `3.1.6`
  - Checkpoint: [FlagRelease/Qwen4-35B-A3B-W4A16-iluvatar-FlagOS](https://modelscope.cn/models/FlagRelease/Qwen4-35B-A3B-W4A16-iluvatar-FlagOS) (`MODEL` converted GGUF with `qwen4exp` metadata, symmetric G32 `Q4_0` routed/shared experts and BF16 dense/activations/KV; `MODEL_SAFETENSORS` original W4A16 safetensors directory containing `model.safetensors.index.json`; `TOKENIZER` local tokenizer directory).

## Quick CPU Regression (No GPU Required)

Run the MR100 template, manifest, runtime safety, and synthetic 2-layer CPU reference checks from the repository root:

```bash
python -m pytest -q tests/mr100/ \
  tests/codegen/triton/candidates/test_local_primitive_preferences.py \
  tests/targets/test_iluvatar_target.py \
  tests/query/test_domain_queries.py
```

Synthetic 2-layer CPU prefill-vs-serial parity smoke test (`run.py --fixture-cpu`):

```bash
EXAMPLE=examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16
FIXTURE=$(mktemp -d)
python - "$FIXTURE" <<'PY'
from pathlib import Path
import sys
from tests.integration.qwen4.gguf_fixture import build_split_checkpoint
build_split_checkpoint(Path(sys.argv[1]), random_seed=21, w4a16=True, stem="Qwen4-W4A16")
PY
python "$EXAMPLE/run.py" \
  --fixture-cpu "$FIXTURE/Qwen4-W4A16-00001-of-00003.gguf" \
  --ids '[13,2,0,33,42,7,16,17,8]' --max-new-tokens 4 --ignore-eos --check-prefill
```

## Build & Verify on MR100

All commands below run from the repository root on an exclusive idle MR100 (`CUDA_VISIBLE_DEVICES=0`). Write compiled libraries and packed weights to an output directory **outside** the repository tree (`OUT_DIR`).

### 1. Compile and Verify the Dual-Bucket Artifact

```bash
set -euo pipefail
: "${MODEL:?path to converted W4A16 model.gguf}"
: "${MODEL_SAFETENSORS:?path to FlagRelease/Qwen4-35B-A3B-W4A16-iluvatar-FlagOS safetensors directory}"
: "${ARTIFACT:?persistent output directory for dual-bucket artifact}"
: "${OUT_DIR:?output directory outside the repository for compiled MR100 libraries}"

export CUDA_VISIBLE_DEVICES=0
export FLAGMEGA_QKV_PIPELINE=0
export FLAGMEGA_QWEN4_MAX_CONTEXT=5120

flagmega compile --model "$MODEL" --full-model --buckets 1,2-2048 \
  --target iluvatar-bi-v150 --emit-executable --no-rdata-cache \
  --output "$ARTIFACT" --json

for phase in decode prefill; do
  flagmega verify "$ARTIFACT/buckets/$phase/ir/final.py" \
    --expect-stage bufferized_tir --expect-dialect bufferized_tir --json
done
flagmega artifact verify "$ARTIFACT" --json
```

### 2. Render & Compile All Pure-Jinja MR100 Operator Libraries

Every MR100 native library is rendered strictly via `jinja2.StrictUndefined` from templates under `src/flagmega/codegen/triton/kernels/.../platforms/iluvatar/bi_v150/*.cu.jinja`. Cached `.so` reuse is bound to template, context, compiler, and flag digests in `$OUT_DIR/build_inputs.json`.

```bash
bash examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16/build_mr100.sh --tuned "$OUT_DIR/tuned.so"
python examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16/build_mr100_mma.py --out-dir "$OUT_DIR"
python examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16/pack_compact_w8a16.py \
  --model-dir "$MODEL_SAFETENSORS" --artifact "$ARTIFACT" --out-dir "$OUT_DIR"
```

The 14 pure-Jinja `.so` libraries produced in `$OUT_DIR` are:
`dense_mma.so`, `moe_mma.so`, `compact_gemv_mma.so`, `shared_mma.so`, `decmoe_packed.so`, `qsa_prefill_mma.so`, `score_flash.so`, `gdn_prefill_mma.so`, `prefill_turbo.so`, `decfuse_mma.so`, `decfast_mma.so`, `hc_prefill_mma.so`, `decgdn.so`, and `rope.so`.

## Numerical Contracts & Parity Scope

| Mode | CLI flags | Recorded `numerical_contract` | Numerical behavior & verified parity |
| --- | --- | --- | --- |
| Default non-MMA (reference) | *(no `--mr100-mma`)* | `qwen4-gguf-w4a16-g32` | Preserves the exact default FlagMega Triton / R43 reference path (`16/16` bit-exact smoke verified on `4096-1`, `c95ed8c2f471`). |
| Opt-in MMA (strict FP32 routed MoE) | `--mr100-tuned-lib ... --mr100-extra-libs-dir ... --mr100-mma --mr100-strict-fp32-moe` | `qwen4-gguf-w4a16-g32` | Keeps FP32 per-route MoE down-projection outputs while using Tensor-Core BF16 MMA GEMV/attention; 4 tie-break tokens differ at steps 1–4 on synthetic random `4096-1` (`60/64` R43 match, `finite_logits=true`). |
| Opt-in MMA (default BF16 routed MoE) | `--mr100-tuned-lib ... --mr100-extra-libs-dir ... --mr100-mma` | `qwen4-gguf-w4a16-g32+bf16-routed-moe` | Halves prefill MoE down-projection traffic via BF16 per-route outputs into the fused routed-sum kernel. Matches `1020/1024` R43 tokens on synthetic random `4096-1`, produces fluent technical Chinese on `reading32`, and matches True B=2 **1024/1024 bit-for-bit** on both sequences. |

## Run Commands

### Smoke Check (Finite Logits + Prefill Parity)

```bash
python examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16/run.py \
  --artifact "$ARTIFACT" --tokenizer "$TOKENIZER" \
  --prompt 'What is FlagMega?' --max-new-tokens 16 --check-prefill
```

### B=1 Formal Benchmark (`4× 4096+1024`)

```bash
python examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16/run.py \
  --artifact "$ARTIFACT" --ids-file "$IDS_4096" \
  --max-new-tokens 1024 --ignore-eos --repeat 4 \
  --mr100-tuned-lib "$OUT_DIR/tuned.so" \
  --mr100-extra-libs-dir "$OUT_DIR" --mr100-mma
```

Add `--mr100-strict-fp32-moe` to retain FP32 per-route MoE outputs.

### True B=2 Batched CUDA-Graph Benchmark (`4× 2×(4096+1024)`)

`run_b2.py` executes two completely independent sequences (`state_0`, `state_1`) in lockstep with shared read-only weights, coalesced B=2 MoE/GEMV/stateful Jinja kernels, and CUDA Graph capture keyed by the full live buffer-pointer tuple:

```bash
python examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16/run_b2.py \
  --artifact "$ARTIFACT" --lib-dir "$OUT_DIR" \
  --ids-0 "$IDS_4096" --ids-1 "$IDS_READING32" \
  --tokenizer "$TOKENIZER" --max-new-tokens 1024 --repeat 4 \
  --jsonl-out "$OUT_DIR/b2_pair.jsonl"
```

## Measured Performance on MR100 (`4096+1024`)

- **Boundary:** Host-visible CUDA-Graph greedy decode on 4096-1 (4096 prompt tokens + 1024 output tokens = 1023 decode intervals, --ignore-eos), warm median over runs 1-3 using the 14-library pure-Jinja MMA bundle; cold run and B=2 pair (120.47 tokens/s warm median) reported separately.
- **Artifact manifest SHA-256:** `75d0d3f85bc0fee5548a55670d6c903857d77a801d1f4f34f7cb4901c73e602b` (`Iluvatar MR-V100 32 GiB`, `0000:35:00.0`, CoreX `5.0.0`, PyTorch `2.10.0+corex.5.0.0`, FlagTree `0.7.1a2+iluvatar3.6`, `FLAGMEGA_QKV_PIPELINE=0`, `FLAGMEGA_QWEN4_MAX_CONTEXT=5120`, 0 added raw `.cu` files).
- **Raw data & reproducible figure:** [`benchmark/mr100-qwen4-w4a16-bench.json`](benchmark/mr100-qwen4-w4a16-bench.json) and [`figures/mr100-qwen4-throughput.svg`](figures/mr100-qwen4-throughput.svg). Re-render the provenance-bound LF SVG from the repository root with:

```bash
python examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16/figures/render_figures.py
```

![Qwen4-35B-A3B W4A16 MR100 Decode Throughput](figures/mr100-qwen4-throughput.svg)

### Current-Tree Per-Run Results (Cold + Warm)

Every run verified `finite_logits=true`, zero kernel fallbacks, and 4/4 bit-identical outputs across repeats.

| Workload | Run | Phase | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Decode ms/tok (mean / p50 / p95) | End-to-End (tok/s) | Output SHA-256 (12 hex) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| B=1 `4096-1` (4096+1024, MMA) | 0 | cold | 1.2287 | 3,335.57 | 75.18 | 13.301 / 13.299 / 13.327 | 69.02 | `da1d8172bac4` |
| B=1 `4096-1` (4096+1024, MMA) | 1 | warm | 1.0987 | 3,730.62 | 75.19 | 13.300 / 13.299 / 13.323 | 69.64 | `da1d8172bac4` |
| B=1 `4096-1` (4096+1024, MMA) | 2 | warm | 1.0990 | 3,729.52 | 75.20 | 13.298 / 13.298 / 13.325 | 69.65 | `da1d8172bac4` |
| B=1 `4096-1` (4096+1024, MMA) | 3 | warm | 1.0996 | 3,727.58 | 75.20 | 13.297 / 13.297 / 13.324 | 69.65 | `da1d8172bac4` |
| B=1 `reading32` (4096+1024, MMA) | 0 | cold | 1.2342 | 3,322.58 | 74.69 | 13.389 / 13.394 / 13.432 | 68.58 | `f2f57d2f7a0d` |
| B=1 `reading32` (4096+1024, MMA) | 1 | warm | 1.1233 | 3,648.92 | 75.11 | 13.313 / 13.312 / 13.341 | 69.46 | `f2f57d2f7a0d` |
| B=1 `reading32` (4096+1024, MMA) | 2 | warm | 1.1209 | 3,656.73 | 75.12 | 13.312 / 13.312 / 13.342 | 69.47 | `f2f57d2f7a0d` |
| B=1 `reading32` (4096+1024, MMA) | 3 | warm | 1.1235 | 3,648.23 | 75.10 | 13.315 / 13.312 / 13.338 | 69.45 | `f2f57d2f7a0d` |
| True B=2 `4096-1 + reading32` (MMA) | 0 | cold | 2.4277 | 3,374.42 | 119.77 | 16.699 / — / — (2 tok/step) | 104.96 | `da1d8172bac4` / `f2f57d2f7a0d` |
| True B=2 `4096-1 + reading32` (MMA) | 1 | warm | 2.2162 | 3,696.43 | 120.47 | 16.602 / — / — (2 tok/step) | 106.66 | `da1d8172bac4` / `f2f57d2f7a0d` |
| True B=2 `4096-1 + reading32` (MMA) | 2 | warm | 2.2176 | 3,694.04 | 120.49 | 16.599 / — / — (2 tok/step) | 106.67 | `da1d8172bac4` / `f2f57d2f7a0d` |
| True B=2 `4096-1 + reading32` (MMA) | 3 | warm | 2.2166 | 3,695.72 | 120.45 | 16.604 / — / — (2 tok/step) | 106.65 | `da1d8172bac4` / `f2f57d2f7a0d` |
| B=1 `4096-1` strict FP32 MoE (4096+64) | 0 | cold | 1.2406 | 3,303.79 | 75.12 | 13.311 / 13.297 / 13.401 | 30.78 | `5b4e81c33899` |
| B=1 `4096-1` strict FP32 MoE (4096+64) | 1 | warm | 1.1098 | 3,693.32 | 75.22 | 13.294 / 13.295 / 13.318 | 32.87 | `5b4e81c33899` |
| B=1 `4096-1` default non-MMA (4096+16 smoke) | 0 | cold | 70.8625 | 57.80 | 18.39 | 54.387 / 54.248 / 56.555 | 0.22 | `c95ed8c2f471` |

- **Current-tree headline (`4096-1` B=1 warm median):** **75.20** tokens/s decode (**4.09x** vs current-tree default non-MMA smoke **18.39** tokens/s) and **3,729.52** tokens/s prefill.
- **B=2 parity & CUDA Graph coverage:** Both B=2 sequences match their standalone B=1 outputs **1024/1024 bit-for-bit** (`da1d8172bac4` and `f2f57d2f7a0d`), with `graph_captures=2`, `graph_replays=1023/run`, `eager_steps=0`, `batched_compact_ops=80`, `batched_gemv_ops=55`, `batched_moe_ops=160`, `batched_hc_ops=410`, `batched_router_ops=80`, `batched_stateful_ops=70`, `paired_ops=59`, and `skipped_noop_ops=1620`.

### Historical References (Not Reproduced by This Checkout)

Per [`docs/guides/benchmarking.md`](../../../docs/guides/benchmarking.md), earlier-lineage measurements from prior harnesses/packaging are kept separate from the current-tree runs above:

| Historical Reference (`4096+1024`, B=1) | Prefill (tok/s) | Decode (tok/s) | Delta vs current B=1 MMA (`75.20` / `3,729.52`) |
| --- | ---: | ---: | --- |
| FlagMega `prod126` (historical direct baseline) | 449.92 | 44.88 | 8.29× prefill / 1.68× decode |
| vLLM-FL R57 (historical MR100 B=1 ref) | 3,331.19 | 67.41 | +12.0% prefill / +11.6% decode |

## Next Steps

- Review the architecture and layer contracts in [`docs/design/00-architecture.md`](../../../docs/design/00-architecture.md).
- See the documentation map in [`docs/README.md`](../../../docs/README.md) and vendor integration notes in [`docs/vendors/index.md`](../../../docs/vendors/index.md).
- Before opening a PR, run the full lint, stub, doc-link, and portal checks documented in [`CONTRIBUTING.md`](../../../CONTRIBUTING.md).
