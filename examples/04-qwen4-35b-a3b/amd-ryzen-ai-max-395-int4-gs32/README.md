# Qwen4-35B-A3B INT4-gs32 Prefill + Decode on AMD Ryzen AI Max+ 395 (`gfx1151`)

Pure FlagMega C++ HIP codegen (`--target amd-gfx1151 --codegen-backend cpp`, FTT C++ templates + headers, zero hand-rolled standalone runtime engines) for **amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32** on AMD Radeon 8060S (`gfx1151`, RDNA 3.5, 40 CUs / 20 WGPs, 128 GiB unified LPDDR5X).

**Outcome & time**: Compile 4 static buckets (`s1`, `s256`, `s1024`, `s4096`), export a deduplicated 42.6 GiB `flagmega.serve-artifact/v1` bundle, verify every payload SHA-256, and serve OpenAI/Ollama-compatible chat (~15–20 min cold compile; ~15 s warm load).

**Prerequisites**: Follow [Installation](../../../docs/start/installation.md) with ROCm/HIP (`hipcc`) and PyTorch ROCm installed on Linux.

## Key Compiler Capabilities

- **On-the-fly ONNX INT4-gs32 Import & `Q4_0X8` Packing**: Reads AMD's official ONNX GenAI INT4-gs32 Qwen4-35B-A3B checkpoint directly (`OnnxInt4Checkpoint`) and repacks `Q4_0` into 256-value `Q4_0X8` blocks (`nn.pack_q4_0x8_weight`).
- **Decode (`T=1`) & Speculative Verification (`T=2/4/8`)**: Fused persistent C++ HIP program with single-HIP-Graph capture, `v_dot4_i32_iu8` DP4A quantized GEMV, cross-barrier weight prefetching, and deferred GDN update / PLE history rollback slots.
- **Chunked Prefill (`T=256/1024/4096`)**: RDNA 3.5 FP16 WMMA online-dequantizing `Q4_0X8` projections (`q4_0x8_wmma.h`), grouped routed-expert WMMA MoE (`nn.group_routes`) with explicit FP16 per-route rounding declared in the typed IR and `numerical_contract` (`+fp16-routed-moe`, disabled under `floating_point_contract="strict"`), FP32 scalar-broadcast FMA GDN recurrence (`gdn_broadcast.h`), exact per-row QSA WMMA attention (`dense_attention_wmma.h`), and shared leading-weight virtual memory mapping (`MappedReadonlyPool`).

## Pinned Checkpoint & Software Environment

- **FlagMega**: `amd-gfx1151` C++ HIP backend (`--target amd-gfx1151 --codegen-backend cpp`, verified with `flagmega artifact verify --json` and live Radeon 8060S execution)
- **Checkpoint**: `amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32` (Hugging Face revision `ddd740721c058a6cb261f39b37251c7f224fc874`, `genai_config.json` SHA-256 `a095e872ca5f5191d1da0269c89846e214cc27af9bcf21682eaf03527cfc4ab8`)
- **Hardware**: AMD Ryzen AI Max+ 395 / Radeon 8060S Graphics (`gfx1151`, 20 WGPs / 40 CUs, 96.0 GiB HIP pool on 128 GiB unified LPDDR5X)
- **Software**: Ubuntu Linux kernel `7.0.0-48-generic`, ROCm/HIP `7.2.53211`, PyTorch `2.13.0+git733fca1`, Python `3.12.12`
- **GPU-resident Engram**: Auto-enabled by `HostStagedDecodeEntry._auto_device_ngram_table()` (and shared across prefill programs by `HostStagedCppBundleRuntime`) on 64+ GiB HIP devices when `free_bytes >= table_bytes + 8 GiB` (set `FLAGMEGA_DEVICE_NGRAM_TABLE=0` to force host residency or `=1` to force GPU residency)

## Compile & Verify

```bash
CHECKPOINT="/path/to/amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32"
OUT_ROOT="/path/to/artifacts"

# Compile decode (T=1) and prefill chunks (T=256, 1024, 4096) for 32K context
python3 examples/04-qwen4-35b-a3b/amd-ryzen-ai-max-395-int4-gs32/compile.py \
  --checkpoint "$CHECKPOINT" \
  --tokens 1,256,1024,4096 \
  --context-tokens 32768 \
  --output "$OUT_ROOT"
```

## Export Minimal Serve Artifact, Verify & Benchmark

Export a deduplicated 4-bucket `flagmega.serve-artifact/v1` bundle (`assets/rdata_leading.bin` shared once across `s1`, `s256`, `s1024`, `s4096`; 11 files, ~42.6 GiB; zero Triton, zero JIT), verify every payload SHA-256, and run both a WMMA prefill smoke check and the 3-run 16K/32K TTFT + decode benchmark:

```bash
# 1. Export deduplicated 4-bucket C++ serve bundle (11 files total)
python3 -m flagmega artifact export-serve "$OUT_ROOT/s1" \
  --prefill-artifact "$OUT_ROOT/s256" \
  --prefill-artifact "$OUT_ROOT/s1024" \
  --prefill-artifact "$OUT_ROOT/s4096" \
  --output "$OUT_ROOT/serve-bundle"

# 2. Verify every serve-bundle manifest field, shared state ABI, and payload SHA-256
python3 -m flagmega artifact verify "$OUT_ROOT/serve-bundle" --json

# 3. Verify detected Ryzen AI Max+ 395 hardware profile
python3 -m flagmega serve --show-hardware --json

# 4. WMMA prefill smoke check (300 tokens -> exercises s256 WMMA chunk + s1 decode, finite logits)
python3 -c '
import time, torch
from flagmega.serving.backend import ArtifactBackend
backend = ArtifactBackend.load("'"$OUT_ROOT"'/serve-bundle", device="cuda:0")
prompt = [151644, 872, 198] + ([9707, 11, 1265, 374, 264, 1296] * 49)[:292] + [151645, 198, 151644, 77091, 198]
backend.reset()
t0 = time.perf_counter()
backend.prefill(prompt)
tok = backend.sample()
torch.cuda.synchronize()
t1 = time.perf_counter()
assert torch.isfinite(backend.logits).all(), "non-finite logits"
out = [tok]
for _ in range(127):
    backend.append(out[-1])
    out.append(backend.sample())
torch.cuda.synchronize()
t2 = time.perf_counter()
print(f"WMMA smoke (300 tok): ttft={(t1-t0)*1e3:.1f}ms decode={127/(t2-t1):.2f} tok/s first_tokens={out[:8]}")
backend.close()
'

# 5. Reproducible 3-run benchmark: 128-token decode, 16K TTFT (16,384 tok), and 32K TTFT (32,768 tok)
python3 -c '
import time, torch
from flagmega.serving.backend import ArtifactBackend
backend = ArtifactBackend.load("'"$OUT_ROOT"'/serve-bundle", device="cuda:0")
prompt_16 = [151644, 872, 198, 9707, 11, 1265, 374, 264, 1296, 13, 151645, 198, 151644, 77091, 198, 198]
for run in range(1, 4):
    backend.reset()
    backend.prefill(prompt_16)
    tok = backend.sample()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(128):
        backend.append(tok)
        tok = backend.sample()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"DECODE_128 run {run}: {dt*1e3:.1f}ms -> {128/dt:.2f} tok/s ({dt*1e3/128:.2f} ms/tok)")
for n_tok in (16384, 32768):
    prompt = ([9707, 11, 1265, 374, 264, 1296, 315, 279] * (n_tok // 8))[:n_tok]
    for run in range(1, 4):
        backend.reset()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        backend.prefill(prompt)
        tok = backend.sample()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        assert torch.isfinite(backend.logits).all()
        print(f"TTFT_{n_tok} run {run}: {dt:.3f}s ({n_tok/dt:.1f} tok/s) first_tok={tok}")
backend.close()
'
```

## Measured Performance (Two Separate Measurement Boundaries)

### 1. FlagMega (`amd-gfx1151`, Linux ROCm 7.2, 4-bucket `serve-bundle`, zero env vars)

Measured on the compiled 4-bucket pure-FlagMega C++ HIP `serve-bundle` (`s1`, `s256`, `s1024`, `s4096` sharing `19.035 GiB` of leading weights via `MappedReadonlyPool`, exact per-row QSA, no MTP/DFlash) on Linux ROCm 7.2 via command #5 above:

| Workload | Run 1 | Run 2 | Run 3 | Median |
| :--- | :---: | :---: | :---: | :---: |
| Decode (`T=1`, 128 tok, HIP Graph, 16-tok prompt) | 84.14 tok/s (`11.89 ms/tok`) | 83.86 tok/s (`11.92 ms/tok`) | 84.10 tok/s (`11.89 ms/tok`) | **84.10 tok/s** (`11.89 ms/tok`) |
| 16K TTFT (`16,384` tok prefill + first token) | 6.768 s (`2,420.7 tok/s`) | 6.647 s (`2,464.8 tok/s`) | 6.609 s (`2,478.9 tok/s`) | **6.647 s** (`2,464.8 tok/s`) |
| 32K TTFT (`32,768` tok prefill + first token) | 13.534 s (`2,421.1 tok/s`) | 13.750 s (`2,383.2 tok/s`) | 13.695 s (`2,392.6 tok/s`) | **13.695 s** (`2,392.6 tok/s`) |

WMMA smoke check (command #4, 300-token prompt exercising `s256` + `s1` decode): TTFT `372.2 ms`, decode `81.51 tok/s` (`12.27 ms/tok`), finite logits.

Canonical-artifact vs. serve-bundle handoff check (4096-token prefill + 16-token decode handoff): `KL = 0.000e+00`, `max_abs = 0.000e+00`, 16/16 exact greedy token match.

Independent reference validation of explicit FP16 per-route MoE rounding (`nn.routed_bank_down(output_dtype="float16")` -> `nn.hc_inject_routed_rows`, recorded in `numerical_contract` as `+fp16-routed-moe`): compiled `amd-gfx1151` HIP executable on Qwen4 dimensions (`tokens=64, routes=8, width=2048, hidden=512`) matches the independent PyTorch FP16-per-route reference to `max_abs = 2.49e-4` and the pure FP32-per-route reference to `max_abs = 2.71e-4` (covered on CPU by `tests/codegen/cpp/test_amd_prefetch.py`).

### 2. Published AMD Reference (Windows HIP EP v0.5.4 — Separate OS/Runtime Boundary)

From AMD's Day-0 blog ([Qwen4-35B-A3B on AMD Ryzen AI Max](https://www.amd.com/en/developer/resources/technical-articles/2026/day-0-qwen4-35b-a3b-on-amd-ryzen-ai-max.html)) on Windows ONNX Runtime HIP EP v0.5.4 (reported separately; speedup percentages are omitted across unmatched Windows vs. Linux OS/runtime boundaries — `N/A (different OS/runtime boundary)`):

| Workload (AMD Day-0 blog, Windows HIP EP v0.5.4) | Published Value |
| :--- | :---: |
| Decode (no MTP) | 63.8 tok/s |
| 32K TTFT | 14.54 s |

## Serve (Ollama / OpenAI API) & Publish

```bash
# Start Ollama / OpenAI-compatible HTTP server (no env vars needed on 64+ GiB HIP)
python3 -m flagmega serve "$OUT_ROOT/serve-bundle" \
  --checkpoint "$CHECKPOINT" \
  --name qwen4-amd-395

# Smoke-test the running HTTP server with one OpenAI-compatible chat request
curl -sS http://127.0.0.1:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-amd-395","messages":[{"role":"user","content":"Reply with one word: ready"}],"max_tokens":16,"temperature":0}'

# Publish to Hugging Face (variant branch: amd-ryzen-ai-max-395-int4-gs32)
python3 -m flagmega artifact publish "$OUT_ROOT/serve-bundle" \
  --repo FlagRelease/Qwen4-35B-A3B-FlagMega \
  --hardware amd-ryzen-ai-max-395 \
  --quantization int4-gs32 \
  --checkpoint "$CHECKPOINT" \
  --model-name Qwen4-35B-A3B \
  --min-vram-gb 48 \
  --no-private
```

## Next

- See the [Serving Guide](../../../docs/guides/serving.md) for Ollama/OpenAI API endpoints, Hub downloads, and multi-card publishing.
- See the [CLI Reference](../../../docs/reference/cli.md) for all `--fixed-tokens`, `--context-tokens`, `--qsa-query-block`, and `--prefill-artifact` options.
