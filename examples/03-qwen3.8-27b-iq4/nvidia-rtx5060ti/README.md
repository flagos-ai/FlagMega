# Qwen3.8 27B IQ4_XS — NVIDIA RTX 5060 Ti 16 GB

Decode-only inference for a 64-layer Qwen3.8 27B text decoder stored as IQ4_XS, with optional
multi-token prediction (MTP) using the model's own draft layer.

The target is a single 16 GB consumer GPU at 180 W, so the whole design is bandwidth-shaped: every
weight byte is read once per decode step and the arithmetic is chosen to keep the integer dot products
fed rather than to minimise FLOPs.

## What this example covers

- IQ4_XS weight streaming with `dp4a` dot products on CUDA cores, including the per-32-element
  quantisation records and the gate/up fused layout.
- A persistent, multi-column projection kernel shape shared by all weight families, with the
  per-family column counts and occupancy that measured best on this card.
- Gated delta-net (GDN) recurrent state and paged attention state, both kept on device.
- Multi-token verification: one forward call evaluates `T` token rows against a single pass over the
  weights, so weight traffic is amortised over the rows.
- MTP speculative decoding driven by the checkpoint's own draft layer (blk.64), byte-exact to the
  GGUF's IQ4_XS payloads.

## Prerequisites

- An NVIDIA GPU with compute capability 12.0 (this example is tuned for RTX 5060 Ti: 36 SMs,
  448 GB/s nominal HBM bandwidth, 180 W cap).
- CUDA 13.x and a Python environment with a matching PyTorch distribution.
- The Qwen3.8 27B IQ4_XS GGUF checkpoint (14,534,384,640 bytes,
  SHA256 `ea5a3c45d407f9b9e5d2c0d647f0ea600f486f6b86b92b56d0823ba073dae675`).
- A llama.cpp build from the pinned upstream commit `aa631e031e8043809cc9e79ad0a1488dcd80c4db` if you
  want to reproduce the reference comparison.

Install the NVIDIA build of FlagTree with TLE following the
[installation guide](../../../docs/start/installation.md), then install FlagMega with the
GGUF extra:

```sh
env -u FLAGTREE_BACKEND FLAGTREE_TLE=1 python -m pip install /path/to/FlagTree
python -m pip install -e '.[gguf]'
```

Run the commands below from this example's directory:

```sh
cd examples/03-qwen3.8-27b-iq4/nvidia-rtx5060ti
```

## Quick start

Compile the full 64-layer decoder into an immutable trial directory:

```sh
python compile.py \
  --checkpoint /path/to/qwen3.8-27b-IQ4_XS.gguf \
  --trial .local/trials/full64
```

`compile.py` verifies the checkpoint hash and size, packs the weights into read-only images, builds the
graph, and emits the compiled artifact together with a receipt of the toolchain and source identities.
`--rdata-cache-dir` (default `.local/cache/weights`) holds the packed weight images so repeated builds
and benchmark runs reuse them. `--layer` builds a single-layer probe and is intended for backend
bring-up only.

Measure decode throughput against a fresh llama.cpp run:

```sh
python benchmark/measure_candidate.py \
  --output .local/results/baseline \
  --candidate .local/trials/full64/artifact \
  --baseline .local/trials/r000/artifact
```

`measure_candidate.py` runs a numerical gate before timing anything: the first generated tokens must
equal a freshly generated llama.cpp golden, all logits must be finite, and the eager, graph and
reset trajectories must agree. Timing uses host milliseconds per generated token, includes the GPU
greedy selection and one CPU token return, and excludes load, JIT, warmup, state reset and prompt
injection.

For k = 3 speculative decoding, build the four-row target and the checkpoint's draft layer,
then measure the snapshot verify and complete loop:

```sh
python compile.py --checkpoint /path/to/qwen3.8-27b-IQ4_XS.gguf \
  --trial .local/trials/t4 --tokens-per-call 4
python mtp/build_loop.py --checkpoint /path/to/qwen3.8-27b-IQ4_XS.gguf \
  --target .local/trials/t4/artifact --output .local/trials/mtp-k3
python mtp/time_forward_graph.py .local/trials/mtp-k3/target 4 25
python mtp/run_loop.py --prepared .local/trials/mtp-k3 --output .local/results/mtp-k3
```

The loop generates fresh same-build plain-greedy references, discards one warmup per prompt, and
charges 127 tokens in each of two measured runs. The comparison line is llama.cpp's matched caliber,
`predicted_ms + dur(g,a)` over the same 127 tokens: **49.192 tok/s** on the raw prompt and
**42.596 tok/s** on the 69-token chat template. The
[MTP tool documentation](mtp/README.md) describes byte checks, component accounting and KV ownership.

## Layout

| Path | Contents |
| --- | --- |
| `compile.py` | Checkpoint verification, weight packing, graph build, artifact emission |
| `agent_optimizations/iq4_streaming/graph.py` | Graph construction and Q8/Q4 node distribution for the IQ4 path |
| `agent_optimizations/iq4_streaming/native.py` | Native IQ4_XS renderer, including the `dp4a` weight decode |
| `agent_optimizations/iq4_streaming/industry/` | Pinned industry reference kernel used as the fidelity comparator |
| `benchmark/` | Numerical gates, decode timing, llama.cpp reference drivers, report rendering; `job_receipt.py` records each `compile.py` command |
| `benchmark/render_*.py`, `benchmark/refresh_*.py` | The original session's packet drivers. They use the retired workspace tools and that session's `.local/` packets, so they run only from a checkout at `b110f8a`; the committed figures re-render with `flagmega opt figures render` (see [Figures](#figures)) |
| `mtp/` | Target/draft build, speculative loop, snapshot commit, byte checks and timing |
| `artifacts/generated/` | Latest exported codegen: `generated_kernels.py` and the inline-assembly program sources it embeds |
| `artifacts/ir/` | Latest real compiler dumps: `unused_functions_removed/` (the distributed checkpoint) and `bufferized_tir/` (the final artifact IR) |
| `tests/` | Graph and native-lowering tests for the IQ4/Q8 path |

## Measured results

RTX 5060 Ti 16 GB, 180 W, default clocks. The comparison build is upstream `llama.cpp` at commit
`aa631e0`, built with CUDA from that commit, using the same GGUF and the same prompt text, greedy
sampling. For the raw condition the Jinja template is `{{ messages[0]['content'] }}`, so no role or
system tokens are added; the chat condition uses the GGUF's own 69-token template.

Plain decode, one token per step, no speculation:

| | this example | llama.cpp `aa631e0` |
| --- | ---: | ---: |
| ms per token | 35.369 | 35.461 |
| tokens per second | 28.27 | 28.2 |

Multi-token verification with the checkpoint's own MTP layer, k = 3 drafts per step, verified by one
`T = 4` forward with greedy prefix acceptance:

The following measurements come from the tree tools. Plain decode is timed on the `T = 1` artifact of
the four-row builder, built with `python mtp/build_t5_plain.py .local/trials/t1 1 1 1`; the k = 3 rows
are timed on the `--tokens-per-call 4` build from [Quick start](#quick-start). An earlier round of
this work measured 49.910 / 46.147 tok/s using a report-local kernel installer and a private loop
harness; those artifacts are not part of this tree and those numbers are **not** reproduced here.
The figures below are what this tree builds and runs.

| Condition | FlagMega run 1 / run 2 | acceptance | emitted per step | llama.cpp `aa631e0` matched |
| --- | ---: | ---: | ---: | ---: |
| Raw reference prompt | **49.353 / 49.320 tok/s** (20.26 / 20.28 ms/token) | 0.478 | 2.40 | **49.192 / 49.355 tok/s** |
| Same prompt, GGUF chat template | **45.604 / 45.603 tok/s** (21.93 / 21.93 ms/token) | 0.409 | 2.23 | **42.596 / 42.400 tok/s** |

On the chat template this build is **7.1 % ahead of llama.cpp**. On the raw prompt it is **level**:
both runs clear llama.cpp's first run and sit within 0.1 % of its second, and the two-run means differ
by 0.13 %. That is a tie, not a win, and it is reported as one. The llama.cpp numbers are the matched
caliber — `predicted_ms + dur(g,a)` from the same run, charged over 127 tokens. FlagMega uses complete
loop wall time over the same count.

Per-step breakdown of the speculative loop (reference prompt, run 1):

| Component | ms/step |
| --- | ---: |
| three draft forwards (2.296 ms each) | 6.89 |
| `T = 4` verify forward | 40.35 |
| direct draft-KV update | 0.50 |
| commit | 0.74 |
| acceptance, finite checks, host | 0.07 |
| **total** | **48.55** |

The two dominant terms are the verify forward and the draft. The verify is `T = 4` at 40.35 ms; the
`T = 1` build measures 35.369 ms, so the three extra verification rows cost about 5.0 ms total.
Acceptance is 0.478 on the reference prompt, delivering 2.40 tokens per step; the 48.55 ms step
produces 49.3 tokens per second.

The earlier development lineage of this tutorial reported 13.173 ms/token (75.9 tok/s) at `T = 4` with
acceptance 0.85. **That build is not reproduced by this tree** — its loop, its prefix-commit packaging
and its draft synchronization are not present here — so its numbers are not mixed into the table
above. Reproducing them would require that lineage's harness.

The MTP draft is built from the checkpoint's own `blk.64` tensors: the stored combined projection is
split along K into two `5120 × 5120` IQ4_XS halves on quantization-block boundaries, each half
byte-verified to reassemble into the original tensor. The split changes the K-reduction into two
partial sums added together, so the draft is **not** bitwise equal to a single K = 10240 dot product;
the measured maximum logit difference against a float32 reference is 0.209748268 with matching top-1.
This is acceptable because the draft only proposes and every accepted token is confirmed by the
target; it is not a claim of cross-implementation equivalence.

Draft cost: 2.296 ms per token, 901,040,800 weight bytes per token, 392 GB/s effective.

## Figures

The figures come from two lineages, and both are derived, never typed. The three capture
figures are rendered from one captured invocation of the compiled artifact. The two run
figures are the optimization run's record, published from its verified state by
`flagmega opt figures publish`. Every figure is drawn by FlagMega's maintained renderer;
the inputs, the derived datasets and their SHA-256 pins live under `figures/`, and each
source binds its packaged template by id. From the repository root, a figure can be
re-rendered from its pinned source:

```sh
flagmega opt figures render \
  --source examples/03-qwen3.8-27b-iq4/nvidia-rtx5060ti/figures/sources/graph-trace.json \
  --output examples/03-qwen3.8-27b-iq4/nvidia-rtx5060ti/figures/graph-trace.svg
```

The run figures can be refreshed from the run's work directory:

```sh
flagmega opt figures publish \
  --work-dir examples/03-qwen3.8-27b-iq4/nvidia-rtx5060ti/.local/opt-run \
  --output examples/03-qwen3.8-27b-iq4/nvidia-rtx5060ti/figures
```

`tests/examples/test_example_03_figures.py` checks that every committed SVG is
byte-for-byte what the renderer draws from its source.

| Figure | Contents |
| --- | --- |
| [graph-trace.svg](figures/graph-trace.svg) | Start/end of all 1,157 executed kernel invocations of one decode step, grouped by operator family |
| [operator-latency.svg](figures/operator-latency.svg) | Device time per operator family, longest first, summed over the same invocation |
| [backend-comparison.svg](figures/backend-comparison.svg) | Decode throughput per scenario (plain decode, MTP speculation) with one bar per framework |
| [history.svg](figures/history.svg) | The optimization run's verified throughput per loop: baseline, the best build of the run, and the milestone the target closed on |
| [comparison.svg](figures/comparison.svg) | Baseline, best build and task SOTA side by side, in tokens per second |

The run figures plot decode throughput in tokens/s whatever the task's target metric is — here
bandwidth utilization. Each plotted value is recomputed at render time from the job's own
per-run times (`tokens_per_step × 1000 / ms`, median of three runs) and checked against the
pinned state snapshot in `figures/snapshots/`; a row whose value disagrees with those times
does not render. Whether a loop counts as a gain stays on the task metric: the milestone is
achieved because the verified build moved bandwidth utilization from the baseline to 91.04 %,
and its plotted heights are throughput (1.96 → 28.52 tokens/s).

The captured invocation covers 35.494 ms of kernel activity; `figures/data/whole-model.json`
records 35.369 ms per step for the same build measured by CUDA-graph replay
(28.27 tokens/s). The llama.cpp bars come from an upstream `llama.cpp` build at commit
`aa631e0`, measured on the same checkpoint and prompt with greedy sampling. The run's
comparison figure is a different build lineage: it records the run's own baseline, best and
task SOTA (an upstream `llama.cpp` at commit `4413a19`), measured inside the optimization run.

All four backend cells are measured: plain decode and MTP k = 3, the latter under both the raw
prompt and the GGUF chat template, with one bar per framework inside each scenario. Each bar carries
its measured value; the underlying run records, acceptance counts and per-step breakdowns are in the
report of the round that produced them.

## Notes and limitations

- Everything above is measured at default clocks, not frequency-normalised. The memory clock was
  13801 MHz on both sides; automatic SM boost differed slightly between the two implementations.
- The draft capacity differs: this example allocates 64 positions for raw prompts and 128 for chat
  prompts, while llama.cpp allocates against the full 4096-token target context. All measured
  sequences fit.
- Generation windows are 127 charged tokens per condition. Longer contexts and longer generations were
  not measured, and no cross-backend floating-point equivalence is claimed — only token identity
  against a sequential decode-1 reference on this implementation.
- The multi-token path is numerically exact against sequential decode-1 on every row, but it is not
  bitwise identical to llama.cpp.

## Next

- [Examples index](../../README.md) — the other tutorials and how to choose one.
- [Benchmarking](../../../docs/guides/benchmarking.md) — the method this report follows.
- [Artifacts](../../../docs/guides/artifacts.md) — verification, layout, and provenance.
- [Serving](../../../docs/guides/serving.md) — run a compiled artifact as a chat session.
