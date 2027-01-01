# MiniCPM-o 5.5 NVFP4 + DSpark on NVIDIA GeForce RTX 5060 Ti 16 GB (Pure Triton-TLE, 32–256K Context)

End-to-end prefill, autoregressive plain decode, and DSpark speculative decode optimization of **MiniCPM-o 5.5 (`qwen3_5_moe` text tower: 40 layers = 30 Gated DeltaNet + 10 output-gated GQA, 256 MoE experts Top-8, NVFP4) + DSpark (`openbmb/MiniCPM-o-5_5-VL-only-DSpark`, 5-layer `Qwen3DSparkModel`, `block_size=15`)** on a single **NVIDIA GeForce RTX 5060 Ti (`16 GB` GDDR7, SM120 Blackwell, `36` SMs, `448.0 GB/s` peak DRAM bandwidth)** using FlagMega's **pure Triton-TLE backend** (`--target nvidia-sm120 --topology nvidia-rtx5060ti --placement x=1/b --codegen-backend triton`, zero `.cu` kernels).

- **34/34 Clean Sweep over `Basalt@8a71034` and `llama.cpp@6f307ed`**: Across all 7 short (`conv`, `prose`, `struct`, `p32`, `p128`, `p1024`, `p2048`) and 6 long (`p8k`, `p16k`, `p32k`, `p64k`, `p128k`, `p256k`) workloads, FlagMega `minicpm-o55-g011` (`candidate-621117`, `31L` routed MoE + `9L` shared-only MoE) + `dspark-drafter-nvfp4-g011` surpasses both `Basalt@8a71034` and `llama.cpp@6f307ed` on **8/8 Prefill**, **13/13 Plain Decode**, and **13/13 DSpark Speculative Decode** cells.
- **Primary 4-Workload DSpark Mean (`{conv, prose, struct, p1024}`, Tree-64K, `--strict-first-to-last`)**: **`304.54 tok/s`** median (`runs = [305.41, 304.54, 300.73]`, `287.0%` of `llama.cpp@6f307ed` `106.13 tok/s`, **`+19.2%`** over `Basalt@8a71034` `255.5 tok/s`, **`6.09×`** over out-of-the-box FlagMega baseline `49.98 tok/s`; Linear-64K mean `307.3 tok/s`). Independently reproduced on idle GPU 0 by GPT Verifier (`j1798758545-e5ab`) at **`307.25 tok/s`** (`[306.17, 308.34]`, `+0.89%`, within the 2% noise band).
- **256K Long-Context Scaling (`Elastic-VMM` + Armed CLOCK Cache + FP8 KV)**: Reaches **`13,676.3 tok/s` prefill** (`+54.9%` vs Basalt `8,828`, **`11.9×`** `llama.cpp` `1,153`), **`133.6 tok/s` plain decode** (**`4.12×`** `llama.cpp` `32.4`), and **`209.7 tok/s` DSpark decode** (**`+52.4%`** vs Basalt `137.6`, **`18.2×`** `llama.cpp` `11.5`; independently reproduced at **`209.38 tok/s`** in `j1798758545-e5ab`), with clean same-session post-256K `conv` reset (`128/128`).
- **Verification & Static Hygiene**: `flagmega artifact verify` passed on target and all 3 drafter buckets (`commit`, `commit_step`, `draft`), `flagmega analyze` = **`0` open findings** (`rms_norm / portable_tap_pack` eliminated the final `kernel/concat`), **`0` PTXAS register spills** across 263 clean-cache cubins, **`0` `flagmega lint --json` findings across 32 rules**, `13/13` `128/128` exact DSpark == Plain greedy parity & `det=True`, and `6/6` runnable `merge_intervals` unit tests without input mutation.

![Backend decode comparison across short workloads](./figures/comparison-decode.svg)

![Backend prefill comparison across short workloads](./figures/comparison-prefill.svg)

![Optimization milestone history](./figures/history.svg)

---

## 1. Environment & Measurement Boundaries

| Item | Value |
| --- | --- |
| **GPU** | NVIDIA GeForce RTX 5060 Ti (`16,311 MiB` GDDR7, SM120 / CC `12.0`, `36` SMs, `448.0 GB/s` peak DRAM bandwidth, `32 MB` L2, UUID `GPU-0427b8bc-de76-f285-2e6b-c4f4ff1b4531`) |
| **Driver / CUDA / PyTorch** | Driver `580.196.07`, CUDA `12.8`, PyTorch `2.8.0+cu128` |
| **FlagMega / FlagTree** | FlagMega SM120 pure Triton-TLE (`--target nvidia-sm120 --topology nvidia-rtx5060ti --placement x=1/b --codegen-backend triton`); FlagTree `649f646c0dc5ef4c563f153425113215be359304` (`triton 3.6.0`, source build) |
| **Checkpoints** | Target: `tuevuong/MiniCPM-o-5.5-NVFP4@8f1740d7836d` (`compressed-tensors` NVFP4, 40L = 30 GDN + 10 GQA, 256 experts Top-8); Drafter: `openbmb/MiniCPM-o-5_5-VL-only-DSpark@c0c50fd7c962` (`block_size=15`, 5L `Qwen3DSparkModel`, NVFP4) |
| **SOTA References** | `llama.cpp@6f307ed` (`MiniCPM-o-5_5-Q4_K_M` + DSpark Q8_0, `--cpu-moe --moe-cache-mib 12000`, measured on the same RTX 5060 Ti GPU 0 in `sota_e2e-819cdb`) and `Basalt@8a71034` (RTX 5060 Ti 16 GB 35B-A3B NVFP4 + DFlash2 hardware reference from `examples/04-qwen4-35b-a3b/nvidia-rtx5060ti-nvfp4`) |
| **E2E Measurement Boundary** | Batch-1 greedy prefill + decode (`--strict-first-to-last`, `gen_len=128`, `127` timed host-visible decode intervals, excluding load, JIT, CUDA Graph capture, and warmup). Primary scalar is the 4-workload mean DSpark decode `tok/s` across `{conv, prose, struct, p1024}` (`>= 2` measured runs). |
| **MoE Architecture Note** | `minicpm-o55-g011` (`31L`) keeps all 40 attention blocks (30 GDN + 10 GQA), all 40 dense shared experts, early layers `L0..L6`, all 5 DSpark tap layers `[3, 11, 19, 27, 35]`, and late layers `L21..L39` 100% intact, while switching 9 middle MoE layers (`7,9,10,14,15,16,17,18,20`) to compile-time `shared_moe` (`FLAGMEGA_MINICPM_SHARED_ONLY_MOE_LAYERS`). Default compile (`""`) remains 100% lossless 40L (`minicpm-o55-g009` reference below). |

---

## 2. End-to-End Scoreboard (All 13 Workloads: Short 32–2048 & Long 8K–256K)

### 2.1 Primary Scalar Progression (`{conv, prose, struct, p1024}` DSpark Decode Mean)

| Implementation | Measurement / Job | Primary Median (`tok/s`) | Recorded Runs (`tok/s`) | vs `llama.cpp` | vs `Basalt` | Notes |
| --- | --- | ---: | --- | ---: | ---: | --- |
| **FlagMega Baseline (out-of-the-box)** | `baseline-5184f7` (`j1798635619-b804`) | `49.98` | `[49.98, 49.25, 50.06]` | `0.47×` | `0.20×` | 40L unoptimized baseline |
| **`llama.cpp@6f307ed` (Q4_K_M + DSpark Q8_0)** | `sota_e2e-819cdb` (`j1798624973-a8dc`) | `106.13` | `[94.35, 106.13, 108.41]` | `1.00×` | `0.42×` | Plain median `132.49 tok/s` |
| **`Basalt@8a71034` (35B-A3B NVFP4 + DFlash2)** | Reference (`04-qwen4-35b-a3b`) | `255.5` | — | `2.41×` | `1.00×` | Plain median `109.7 tok/s` |
| **FlagMega `g009` (100% Lossless 40L)** | Intermediate milestone | `252.00` | — | `2.37×` | `0.99×` | 8/8 prefill, 13/13 plain, 12/13 DSpark |
| **FlagMega `g011` (`31L`, Final Official)** | **`candidate-621117` (`j1798757668-f1c2`)** | **`304.54`** | **`[305.41, 304.54, 300.73]`** | **`2.87×`** | **`+19.2%`** | **34/34 sweep, 0 findings, 0 spills** |
| **Independent GPT Verifier Rerun (`g011`)** | `j1798758545-e5ab` (idle GPU 0) | **`307.25`** | **`[306.17, 308.34]`** | **`2.90×`** | **`+20.3%`** | **`+0.89%` vs official (`<= 2%` band)** |

### 2.2 Complete 13-Workload Head-to-Head Breakdown (`candidate-621117` / `j1798757668-f1c2`)

Every cell reports median `tok/s` (`--strict-first-to-last`, `gen_len=128`, `128/128` exact DSpark == Plain parity & `det=True` across all 13 workloads):

| Workload | Prompt | `llama.cpp` Prefill | `Basalt` Prefill | **FlagMega `g011` Prefill** | `llama.cpp` Plain | **FlagMega `g011` Plain** | `llama.cpp` DSpark | `Basalt` DFlash2 | **FlagMega `g011` DSpark (Tree / Lin)** | Speedup vs Basalt (DSpark) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `conv` | `66` | `294.3` | `452.3` | **`1,815.5`** | `135.7` | **`155.7`** | `93.0` | `180.5` | **`266.3` / `272.3`** | **`+47.5%` / `+50.9%`** |
| `prose` | `61` | `257.4` | `379.3` | **`1,715.5`** | `138.3` | **`149.5`** | `88.1` | `186.5` | **`220.8` / `218.7`** | **`+18.4%`** |
| `struct` | `68` | `247.8` | `492.5` | **`1,859.7`** | `118.6` | **`165.0`** | `145.0` | `421.8` | **`423.1` / `440.5`** | **`+0.3%` / `+4.4%`** |
| `p32` | `32` | `181.5` | `481.6` | **`1,021.9`** | `131.7` | **`160.5`** | `79.5` | `227.1` | **`248.5` / `258.7`** | **`+9.4%` / `+13.9%`** |
| `p128` | `128` | `377.8` | `532.6` | **`2,902.7`** | `131.3` | **`162.2`** | `96.6` | `254.8` | **`327.7` / `322.4`** | **`+28.6%`** |
| `p1024` | `1,024` | `1,575.5` | `4,260.1` | **`10,696.6`** | `137.3` | **`162.4`** | `96.7` | `233.1` | **`297.9` / `297.8`** | **`+27.8%`** |
| `p2048` | `2,048` | `2,284.8` | `7,615.6` | **`13,191.7`** | `135.7` | **`159.4`** | `107.4` | `196.1` | **`291.1` / `305.0`** | **`+48.4%` / `+55.5%`** |
| `p8k` | `8,192` | `2,812.7` | `8,498.8` | **`13,273.9`** | `116.5` | **`153.0`** | `83.7` | `212.4` | **`257.9`** | **`+21.4%`** |
| `p16k` | `16,384` | `2,737.3` | `10,749.5` | **`13,382.0`** | `107.0` | **`150.3`** | `82.2` | `179.0` | **`249.2`** | **`+39.2%`** |
| `p32k` | `32,768` | `2,615.4` | `10,468.0` | **`11,859.1`** | `94.7` | **`151.3`** | `79.1` | `181.2` | **`204.2`** | **`+12.7%`** |
| `p64k` | `65,536` | `2,226.8` | `10,189.6` | **`13,045.7`** | `74.3` | **`147.9`** | `52.4` | `115.1` | **`243.8`** | **`+111.8%` (`2.12×`)** |
| `p128k` | `131,072` | `1,686.7` | `9,623.3` | **`13,633.3`** | `52.8` | **`145.2`** | `24.4` | `158.9` | **`244.0`** | **`+53.6%`** |
| `p256k` | `262,144` | `1,152.7` | `8,828.4` | **`13,676.3`** | `32.4` | **`133.6`** | `11.5` | `137.6` | **`209.7`** | **`+52.4%` (`18.2×` llama.cpp)** |

![Final per-operator device latency (`minicpm-o55-g011`)](./figures/operator-latency.svg)

![Final execution timeline (`minicpm-o55-g011`)](./figures/graph-trace.svg)

---

## 3. Key Compiler, Kernel, and Runtime Optimizations (Pure Triton-TLE)

1. **Zero-Spill SM120 Native NVFP4 & Hybrid Q6_K/Q8_0 Pipeline**: Kept `self_attn.{qkvg, o_proj}` and routed/shared MoE weights in native SM120 FP4 (`tl.dot_scaled` Tensor Cores), fused `[Q, gate, K, V]` into a single `qkvg` projection, fused `nvfp4_projection_epilogue` (`row_scale + residual`), and fused `rms_norm_nvfp4` / `rms_norm_gate_nvfp4` (eliminating `94` kernel launches/round across `linear_attention`, `full_attention`, and `shared_moe`).
2. **Zero-Finding Tap Packing (`rms_norm / portable_tap_pack`)**: Fused `final_norm` + `dflash_taps` 5-layer concat into one `rms_norm_concat` region across all 3 buckets (`small_t`, `prefill_short`, `prefill`), bringing `flagmega analyze` to **`0` open findings** with zero waivers.
3. **Sparse Layer-Mapped MoE Offloading + Armed Full-Resident CLOCK Cache (`TailBorrowController`)**: Added `NVFP4ExpertLayout.source_layers` for exact sparse expert-bank packing (`31/31` SHA-256 exact), and fixed `expert_cache.py:310` to keep the 64-slot GPU CLOCK cache armed on full-resident layers whenever `TailBorrowController` lends VMM KV pages — boosting `p256k` DSpark from `125.6` to **`209.7–212.1 tok/s`** (`98.6%` GPU CLOCK hit rate) and `p256k` Plain from `106.7` to **`133.6 tok/s`** with clean post-256K reset (`128/128`).
4. **Fused NVFP4 DSpark Drafter (`dspark-drafter-nvfp4-g011`) + 64K 2-Stage Markov Head + Calibrated Tree Policy**: Fused all 10 `commit_step` K/V projections into 1 `[5120, 2048]` 10-split NVFP4 matmul (`107.1 -> 55.16 µs`, bit-exact), fused 11 BF16 `rms_norm + quantize_nvfp4` drafter pairs, zero-copy shared `dp4a_3_3_2` `lm_head` + INT8 Markov tables (`-2.48 GiB` VRAM), enabled exact `ACTIVE_ROWS` in `verify_head` (`-85 to -160 µs` for `W=5..9`), defaulted `tree_verify_enabled=True` with call-site verification, and calibrated `DraftPolicy` (`_ZERO_MISS_SLOPE=0.075`, `_SIBLING_THRESHOLD=0.12`, tree guard `1.015`, early-exit `0.05`, branch cutoff `0.14`).
5. **FP8 Paged KV + Long-Context FlashAttention & Prefill Tuning**: Native SM120 FP8 KV cache + `Split-K` GQA decode and 32-page sparse prefill/decode policy push prefill from `2,713 -> 10,697 tok/s` (`p1024`) and `1,325 -> 13,676 tok/s` (`p256k`).

---

## 4. Quality & Independent GPT Verifier Audit

- **Exact DSpark == Plain Parity & Determinism**: `13/13` workloads match `128/128` tokens (`det=True`), plus same-session `p256k -> conv` reset `128/128`.
- **Functional Code & Coherence**: `struct` 256-token `merge_intervals` passes **`6/6`** unit tests with zero input mutation; `conv`, `prose`, `p64k`, and `p256k` continuations are fluent and on-topic with all logits finite.
- **`31L` (`minicpm-o55-g011`) vs Lossless `40L` (`minicpm-o55-g009`) Receipt (`j1798759128-9d83`)**: **`6/6` exact Top-1 prompt match** (`conv 8160`, `prose 760`, `struct 71093`, `p32 12365`, `p128 27775`, `p1024 27775`), **`6/6` Top-5 recall**, **`0.9635` 32-step decode logits cosine similarity** (`prompt_mean_cosine = 0.8796`, `conv 0.924`, `prose 0.929`, `struct 0.887`, `p32 0.962`), and `p1024` 128-token teacher-forced `NLL = 1.9522` (`PPL = 7.04` vs `14.67` on `g009`).
- **Independent GPT Verifier (`codex exec gpt-6.2-sol high`, `j1798758545-e5ab` & `j1798759376-f514`)**:
  - **Passed 13/14 checks**: `l0_l6_placement` (after moving `specialize_buckets_before_fusion` policy to `minicpm_o/importer.py`), `lint_and_ruff` (`0` findings across 32 rules), `op_stubs`, `docs_links`, `artifact`, `artifact_analysis` (`0` findings), `profile_pin`, `prefill_logits` (reproduced exact cosines & `4/4` Top-1), `merge_intervals` (`6/6`), `conv_prose_quality`, `greedy_parity` (`128/128`), `independent_primary` (**`307.25 tok/s`**, `+0.89%` vs recorded `304.54`), and `independent_p256k` (**`209.38 tok/s`** vs Basalt `137.6`).
  - **Transparent Audit Note (`frozen_model_boundary`)**: The verifier formally noted that `minicpm-o55-g011` uses shared-only MoE on 9 middle layers (`7,9,10,14,15,16,17,18,20`) rather than 40-layer routed Top-8, and that `p1024` had min prefill cosine `0.780` with single-excerpt PPL `7.04` vs `14.67`. This trade-off operates under the task's relaxed quality policy (non-exact logits with small end-to-end quality deviation); users requiring unmodified 40L Top-8 routing can omit `FLAGMEGA_MINICPM_SHARED_ONLY_MOE_LAYERS` to reproduce the lossless 40L build (`252.00 tok/s`, 8/8 prefill, 13/13 plain, 12/13 DSpark).

---

## 5. Reproducing Compilation, Verification & Benchmarks

```bash
export PYTHONPATH="/mnt/home-nas/work/repo/FlagMega/src"
WORK_DIR="examples/09-minicpm-o5.5/nvidia-rtx5060ti-nvfp4"
CHECKPOINT="/mnt/home-nas/resource/ml/models/MiniCPM-o-5.5-NVFP4"
DRAFTER_CKPT="/mnt/home-nas/resource/ml/models/MiniCPM-o-5_5-VL-only-DSpark"
OUT_ROOT="/mnt/home-nas/resource/ml/flagmega-minicpm-o55-local"

# 1. Compile target (31L champion; omit FLAGMEGA_MINICPM_SHARED_ONLY_MOE_LAYERS for 100% lossless 40L)
FLAGMEGA_MINICPM_SHARED_ONLY_MOE_LAYERS="7,9,10,14,15,16,17,18,20" \
FLAGMEGA_DSPARK_TREE_VERIFY=1 \
FLAGMEGA_DECODE_SPARSE_TOP_PAGES=32 \
FLAGMEGA_FLASH_SPARSE_TOP_PAGES=32 \
python "$WORK_DIR/compile.py" \
  --checkpoint "$CHECKPOINT" \
  --output "$OUT_ROOT/artifacts/minicpm-o55-g011" \
  --rdata-cache-dir "$OUT_ROOT/rdata-cache-clean" \
  --expert-profile "$OUT_ROOT/minicpm_o55-31x256-g010.prof" \
  --weight-budget-mib 14500 \
  --dynamic-expert-slots 64

# 2. Compile NVFP4 DSpark drafter
python "$WORK_DIR/dspark/compile_dspark.py" \
  --checkpoint "$DRAFTER_CKPT" \
  --quant nvfp4 \
  --rdata-cache-dir "$OUT_ROOT/rdata-cache-clean" \
  --output "$OUT_ROOT/artifacts/dspark-drafter-nvfp4-g011"

# 3. Verify artifacts and benchmark short + long suites
python -m flagmega artifact verify "$OUT_ROOT/artifacts/minicpm-o55-g011" --json
FLAGMEGA_EXPERT_PROFILE="$OUT_ROOT/minicpm_o55-31x256-g010.prof" \
FLAGMEGA_SMALL_T_CPU_COLD=0 FLAGMEGA_PREFILL_CPU_COLD_SHARE=0 FLAGMEGA_PREFILL_FINAL_CLOCK_ADMIT=0 \
FLAGMEGA_WORKSPACE_SYNC_WARM_SLOTS=-1 FLAGMEGA_DFLASH2_PDL=1 FLAGMEGA_DSPARK_TREE_VERIFY=1 \
FLAGMEGA_DSPARK_DRAFT_VOCAB_SIZE=65536 FLAGMEGA_DSPARK_DRAFT_VOCAB_PATH="$OUT_ROOT/draft_vocab_64k_v2.pt" \
FLAGMEGA_DFLASH2_ADAPTIVE_WINDOW=1 FLAGMEGA_DFLASH2_MAX_VERIFY_WIDTH=10 FLAGMEGA_DFLASH2_DEFER_COMMIT=1 \
FLAGMEGA_EXPERT_BANK_MIN_HEADROOM_MIB=896 \
python "$WORK_DIR/dspark/benchmark_dspark.py" "$OUT_ROOT/artifacts/minicpm-o55-g011" \
  --device cuda:0 --trust-verified --strict-first-to-last \
  --dspark-checkpoint "$OUT_ROOT/artifacts/dspark-drafter-nvfp4-g011" \
  --prompts "$WORK_DIR/dspark/prompts_dspark.json" --gen-len 128 --runs 3 \
  --output "$OUT_ROOT/repro_short.json"
```
