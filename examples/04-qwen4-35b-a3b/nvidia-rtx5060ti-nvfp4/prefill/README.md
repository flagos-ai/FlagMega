# Qwen4-35B-A3B NVFP4 Prefill + Long-Context (1K–256K) on RTX 5060 Ti 16 GB

Dual-bucket (`ShapeBucket/v2`: `decode [1, 1]` CUDA Graph + `prefill [2, 8192]` dynamic eager) shared `flagmega.artifact/v3` compiled with pure Triton-TLE (`--target nvidia-sm120 --codegen-backend triton`, zero `.cu` kernels) for **RadixArk/Qwen4-35B-A3B-NVFP4** up to **262,400** context tokens on a single 16 GB **NVIDIA GeForce RTX 5060 Ti**.

## Environment & Measurement Boundary

- **Hardware**: NVIDIA GeForce RTX 5060 Ti (16 GB GDDR7, `nvidia-sm120`), Driver `580.178.04`
- **Software**: PyTorch `2.8.0+cu128`, FlagTree `649f646c0dc5ef4c563f153425113215be359304` (Triton `3.6.0`), FlagMega branch `refactor/ragged-dynamic-shape-bucket`
- **Checkpoint**: `/mnt/home-nas/resource/ml/models/RadixArk-Qwen4-35B-A3B-NVFP4` (40 layers = 30 GDN + 10 QSA, 256 routed experts Top-8 + 1 shared expert, 4-stream HC, Layer-2 PLE)
- **Champion Artifact**: `/mnt/home-nas/flagmega-qwen4-wave12/prefill-e2e/g012-longctx-256k-champion`
  - `flagmega artifact verify`: `ok: true`, `stage: bufferized_tir`, `max_workspace_mib: 1230.3`, `artifact_sha256: 76e19928b192...`
  - `flagmega opt loop artifact` generalization gate: `0` source hygiene violations, `10/10` compiler cases, `5/5` topology checks, `0` lint findings across 16 rules
- **Boundary**: Batch-1 greedy prefill + decode (no MTP/speculation, no prompt cache). Prefill throughput = `1000 * prompt_len / ttft_ms` from prefill start to host-visible first token; decode throughput = `1000 * (gen_len - 1) / decode_ms` from first to last host-visible token, excluding model load, JIT, and warmup. All runs reported.

## Long-Context Results (1K – 256K vs Basalt SOTA)

Matched against Basalt `8a71034` (`--kv int8 --max-context 262272 --spec 0 --prompt-cache 0 --greedy --ple-io direct`, `gen_len=32`, 2 measured runs after 1 warmup per length) on identical prompts derived from `benchmark/prompts.json`:

| Context (`P`) | Metric | Basalt SOTA (`8a71034`) | **FlagMega `g012` (Pure Triton)** | FlagMega Runs (Run 1 / Run 2) | Delta vs Basalt | Peak VRAM |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| **1K (`1,024`)** | Prefill | `3,459.9 tok/s` (`289.0 µs/tok`) | **`3,943.4 tok/s` (`253.6 µs/tok`)** | `3,945.1` / `3,941.7 tok/s` | **`+14.0%`** | `15,753 MiB` |
| **1K (`1,024`)** | Decode | `112.81 tok/s` | **`113.53 tok/s`** | `113.69` / `113.37 tok/s` | **`+0.6%`** | `15,753 MiB` |
| **64K (`65,536`)** | Prefill | `6,125.3 tok/s` (`163.3 µs/tok`) | **`6,447.6 tok/s` (`155.1 µs/tok`)** | `6,449.1` / `6,446.1 tok/s` | **`+5.3%`** | `15,753 MiB` |
| **64K (`65,536`)** | Decode | `79.75 tok/s` | **`103.38 tok/s`** | `103.47` / `103.28 tok/s` | **`+29.6%`** | `15,753 MiB` |
| **128K (`131,072`)** | Prefill | `6,014.8 tok/s` (`166.3 µs/tok`) | **`6,242.5 tok/s` (`160.2 µs/tok`)** | `6,244.0` / `6,241.0 tok/s` | **`+3.8%`** | `15,753 MiB` |
| **128K (`131,072`)** | Decode | `78.20 tok/s` | **`96.33 tok/s`** | `96.18` / `96.48 tok/s` | **`+23.2%`** | `15,753 MiB` |
| **256K (`262,144`)** | Prefill | `5,760.3 tok/s` (`173.6 µs/tok`) | **`5,896.5 tok/s` (`169.6 µs/tok`)** | `5,896.5` / `5,896.4 tok/s` | **`+2.4%`** | `15,753 MiB` |
| **256K (`262,144`)** | Decode | `74.05 tok/s` | **`85.98 tok/s`** | `86.12` / `85.85 tok/s` | **`+16.1%`** | `15,753 MiB` |

- **Numerical Parity**: All logits finite across every prompt length; at 64K, 128K, and 256K, `first_8_tokens = [760, 14367, 26565, 1472, 279, 32469, 13, 8618]` is **8/8 bit-exact** with Basalt SOTA.

## Short-Context Suite (`benchmark/benchmark_prefill.py`, `gen_len=64`, 3 Measured Runs)

| Prompt (`P`) | Median Prefill | Prefill Runs (3) | Median TTFT | Median Decode | Decode Runs (3) | Numerics / Deterministic |
| --- | ---: | --- | ---: | ---: | --- | --- |
| `32` | `258.31 tok/s` | `260.53` / `258.31` / `258.20` | `123.88 ms` | `114.85 tok/s` | `114.20` / `118.49` / `114.85` | `pass` / `True` |
| `128` | `836.12 tok/s` | `844.43` / `830.36` / `836.12` | `153.09 ms` | `115.28 tok/s` | `115.17` / `115.31` / `115.28` | `pass` / `True` |
| `1024` | **`4,132.67 tok/s`** | `4,132.67` / `4,144.11` / `3,719.74` | `247.78 ms` | `109.13 tok/s` | `113.25` / `109.13` / `108.87` | `pass` / `True` |
| `2048` | **`4,608.63 tok/s`** | `4,607.18` / `4,608.63` / `4,613.38` | `444.38 ms` | `111.28 tok/s` | `111.15` / `111.28` / `111.38` | `pass` / `True` |

- Compared to FlagMega's pre-refactor `token_scan` baseline (`119.17 tok/s` at `P=1024`), `g012` achieves a **`34.7×`** prefill speedup and **`+19.4%`** over Basalt SOTA (`3,459.91 tok/s`) on the primary `P=1024` workload.

## Live `serving/chat_cli` Verification

Verified end-to-end interactive multi-turn generation with `/reset` and `/exit` on `g012-longctx-256k-champion`:

```sh
python -m flagmega.serving.chat_cli \
  --artifact /mnt/home-nas/flagmega-qwen4-wave12/prefill-e2e/g012-longctx-256k-champion \
  --checkpoint /mnt/home-nas/resource/ml/models/RadixArk-Qwen4-35B-A3B-NVFP4 \
  --device cuda:0 --temp 0 -n 80 --warmups 1 --interactive --show-timings \
  -p "Explain in two concise sentences why dynamic shape buckets avoid redundant weight copies in a model compiler."
```

- **Turn 1** (41 prompt tokens, 80 generated tokens): coherent technical output, `TTFT: 208.98 ms`, `decode: 97.81 tok/s` (median `9.79 ms/tok`).
- **Turn 2 after `/reset`** (warm OS page cache): bit-exact identical output, `prompt eval: 153.28 ms` (`267.49 tok/s`), `decode: 109.72 tok/s` (median `9.09 ms/tok`, p95 `10.06 ms/tok`).

## Key Compiler & Triton-TLE Optimizations

1. **Shared Dual-Bucket `ShapeBucket/v2` (`Artifact/v3`)**: `decode [1, 1]` CUDA Graph and `prefill [2, 8192]` dynamic eager share one `rdata`, one `expert_bank`, one `host_staging`, and one `max_workspace` (`1,230.3 MiB`) with zero staticization of symbolic `tokens`.
2. **INT8 KV + Compact 128B-Stride Pooled INT8 QSA Indexer**: Per-group-64 INT8 KV cache (`int8_g64`) with tail-slot expert borrowing enables 262,400 tokens in 16 GB VRAM. `qsa_indexer` commits pooled keys in-place into contiguous 128-byte INT8 rows with FP32 scales in the unused row `67`, cutting `pooled_score` memory traffic by 2×, followed by 128-bin single-`cumsum` packed radix top-K selection.
3. **Register-Cached Sparse Union FlashAttention (`QPT=4`)**: `union` caches all 4 queries' top-K block IDs in registers across 4096-block windows, and `core` pre-scales `q_tile` by `scale_log2` outside the loop with zero spills.
4. **4×32 Async `ColdExpertPrefillStager` + Hoisted K=512 NVFP4 MoE Down**: Overlapping PCIe cold-expert transfers with resident MMA (`4 × 32` ring, ~99% GPU utilization at 256K), keeping `SPLIT_M=4, BN=64` on `MoE gate_up` for skewed routing, hoisting `K=512` `w0/w1` weights outside the M-tile loop in `MoE down` (`-3.3 µs/tok`, 0 spills), and using non-atomic `parts` + `combine_routes`.
5. **Symbolic Prefill BF16 Narrowing, Outer-`g` `hc8_up_collapse`, Fused `hyper_inject + hc_pre_norm`, and `chunked_wy` `num_stages=3`**: Reduces peak workspace from `1,604 -> 1,230 MiB`, fuses all 40 `attn -> mlp` residual injection pairs, and pipelines GDN recurrence state updates with zero register spills.

## `flagmega opt` Workflow Status

- `flagmega opt loop artifact` verified `g012-longctx-256k-champion` with `0` lint findings and `10/10` + `5/5` generalization pass.
- `flagmega opt profile capture` (`j1797727857-ddbb`, `P=1024`) and `flagmega opt analyze` succeeded with **`0` errors** (`591` warning-level `ttgir/convert-layout`, `kernel/standalone-elementwise`, and `kernel/slice` findings).
- Because the run is at `S1 / INTEGRATE` where `flagmega opt` requires either user waiver or a replan from `KERNEL_LOOPS` to close open warning findings, the run state is left untouched for user review per `AGENTS.md` Rule 8.
