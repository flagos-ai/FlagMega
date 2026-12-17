# Qwen4-35B-A3B Q4_0 on Radxa Orion O6N (CIX CD8180) CPU

Compile the Qwen4-35B-A3B Q4_0 graph to verified `cpu-aarch64` C++ artifacts
(`cpu-worker/v1`, int8 activations) and run them inside an **unmodified llama.cpp**
process through the ggml-flagos cpu-aarch64 provider. llama.cpp owns the weights,
KV cache and GDN state; FlagMega executes the compiled decode and prefill programs.

## Requirements

- Radxa Orion O6N (CIX CD8180): 8× Cortex-A720 big cores @ 2.6 GHz, 30 GB RAM,
  NVMe ext4. Benchmarks pin the 8 big cores with `taskset -c 0,1,6-11` and avoid
  the 4 Cortex-A520 little cores.
- clang-19 (`/usr/bin/clang++-19`, ships `omp.h` for `-fopenmp`). The build pins it
  automatically; override with `FLAGMEGA_CPU_CXX`.
- FlagMega with the GGUF extra (or run from the source tree with `PYTHONPATH=src`).
  See the [installation guide](../../../docs/start/installation.md).
- A Qwen4-35B-A3B-Q4_0.gguf (llama.cpp qwen4exp) checkpoint.
- External runtime dependencies, provisioned separately on the board (not in this
  repository): the llama.cpp `build-kai` bin dir (clang-19 + KleidiAI), the
  ggml-flagos provider `libggml-flagos.so`, and `libflagmega_rt.so` from the
  artifact build. The [bench harness](../../../scripts/arm_cpu/qwen4_bench.sh)
  header lists every path and environment variable.

## Compile and verify

Run from the repository root. Set `CHECKPOINT` to the GGUF and `OUT_ROOT` to the
output directory. The default is the k15 fusion口径 (`--fused-hc-norm
--ple-table-input`, int8 activations, 8 workers); pass `--no-fused-hc-norm` /
`--no-ple-table-input` to build the unfused chain.

```sh
python3 examples/04-qwen4-35b-a3b/radxa-orion-o6n-q4_0/compile.py --checkpoint "$CHECKPOINT" --output "$OUT_ROOT"
```

`compile.py` drives [scripts/arm_cpu/build_ggml.py](../../../scripts/arm_cpu/build_ggml.py):
it emits `OUT_ROOT/decode` and `OUT_ROOT/prefill{512,128,32,8}` artifacts sharing one
readonly weight pool (18.74 GiB), plus `ggml-cpu.manifest` and `share.map`, then runs
`flagmega artifact verify` on every emitted artifact. Pass `--rdata-cache DIR` to
reuse a packed weight cache across builds.

## Run

The provider loads the manifest inside llama-bench. With the external dependencies
provisioned (see the harness header for `B`, `PROVIDER`, `RT_LIB`, `GGUF`), run the
fixed measurement protocol — 1 discarded pp512 warmup, then 3 rounds of pp512/tg128:

```sh
OUT="$OUT_ROOT" bash scripts/arm_cpu/qwen4_bench.sh
```

For interactive text generation, point the same provider environment at llama-cli
instead of llama-bench. The [benchmark guide](../../../docs/guides/benchmarking.md)
explains the numerical gate and timing boundary.

## Performance

qwen4_bench.sh harness (1 pp512 warmup + 3 rounds pp512/tg128, -r 3) on 8 Cortex-A720 big cores (taskset 0,1,6-11), k15 fusion, 18.74 GiB rdata pool MADV_POPULATE_READ resident

Measured on the refactored `arm-cpu-qwen4-pr33` code (compiler output byte-identical
to the pre-refactor artifact), 3 rounds × 3 reps, every round reported:

| Metric | FlagMega (k15), rounds 1/2/3 | llama.cpp build-kai baseline | Speedup |
| --- | --- | --- | --- |
| tg128 decode | 14.18 / 14.34 / 14.33 tok/s (median 14.33) | 12.16 tok/s | +17.8% |
| pp512 prefill | 68.95 / 68.40 / 69.29 tok/s | 53.72 ± 0.83 tok/s | see note |

Baseline: llama.cpp build-kai (clang-19 + KleidiAI), 8 big cores, dotprod/i8mm/bf16/SVE2.
The boundary is synchronous llama-bench in-process throughput, not a standalone
FlagMega artifact run.

**pp512 protocol note.** The harness keeps the rdata pool resident across rounds, so
its pp512 (~68.9 tok/s) runs higher than the stricter chunked A/B protocol in the
[final report](../../../docs/arm-cpu/QWEN4_35B_A3B_FINAL_REPORT.md) §3, which clears the
counterpart version's rdata pages between blocks (pp512 65.95 / 66.16 / 65.51, +22.7%
vs the same 53.72 baseline; tg128 14.28 / 14.30 / 14.31). tg128 agrees across both
protocols. Read the pp512 speedup with its protocol boundary; the report's A/B figure
is the conservative same-session comparison.

## Correctness

The k15 fusion is bit-for-bit identical to the unfused chain: a separate-process
numerical gate (P3) compares logits and GDN recurrent state at steps 8/16/32 with
`torch.equal`. See the [final report](../../../docs/arm-cpu/QWEN4_35B_A3B_FINAL_REPORT.md)
§3 for the full protocol and the k13 vs k15 A/B comparison.

## Limitations

- The measured口径 is llama-bench in-process with the ggml-flagos provider, not
  `flagmega artifact run` or `flagmega serve`; the provider and llama.cpp build are
  external repositories.
- Results are specific to the 8 Cortex-A720 big cores of the CIX CD8180. A different
  aarch64 core count or microarchitecture is a different result.