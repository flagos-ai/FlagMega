# Qwen4-35B-A3B INT4-gs32 Prefill + Decode on AMD Ryzen AI Max+ 395 (`gfx1151`)

Pure FlagMega C++ HIP codegen (`--target amd-gfx1151 --codegen-backend cpp`, FTT C++ templates + headers, zero hand-rolled standalone runtime engines) for **amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32** on AMD Radeon 8060S (`gfx1151`, RDNA 3.5, 40 CUs / 20 WGPs, 128 GB unified LPDDR5X).

## Key Compiler Capabilities

- **On-the-fly ONNX INT4-gs32 Import & `Q4_0X8` Packing**: Reads AMD's official ONNX INT4-gs32 checkpoint directly (`OnnxInt4Checkpoint`) and repacks `Q4_0` into 256-value `Q4_0X8` blocks (`nn.pack_q4_0x8_weight`).
- **Decode (`T=1`) & Speculative Verification (`T=2/4/8`)**: Fused persistent C++ HIP program with single-HIP-Graph capture, `v_dot4_i32_iu8` DP4A quantized GEMV, cross-barrier weight prefetching, and deferred GDN update / PLE history rollback slots.
- **Chunked Prefill (`T=256/1024/4096`)**: RDNA 3.5 FP16 WMMA online-dequantizing `Q4_0X8` projections (`q4_0x8_wmma.h`), grouped routed-expert WMMA MoE (`nn.group_routes`), chunked WMMA GDN (`gdn_sequence.h`), exact per-row QSA FlashAttention (`dsa_prefill_rows.h`), and shared leading-weight virtual memory mapping (`MappedReadonlyPool`).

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

## Measured Performance (AMD Ryzen AI Max+ 395, `gfx1151`, `FLAGMEGA_DEVICE_NGRAM_TABLE=1`)

Measured from compiled pure-FlagMega C++ HIP artifacts (`s1` + `s4096`, sharing `19.035 GiB` of leading weights via `MappedReadonlyPool`, exact per-row QSA, no MTP/DFlash):

| Workload | FlagMega (`amd-gfx1151`, pure C++ codegen) | AMD HIP EP (blog baseline) | Delta |
| :--- | :---: | :---: | :---: |
| Decode (`T=1`, 128 tok, HIP Graph) | **84.58 tok/s** (`11.82 ms/tok`) | 63.8 tok/s | **+32.6%** |
| 16K Prefill (`4 × 4096`) | **6.73 s** (`2,435.8 tok/s`) | — | — |
| 32K Prefill (`8 × 4096`) | **13.99 s** (`2,342.8 tok/s`) | 14.54 s (`2,253.6 tok/s`) | **+4.0% (-0.55 s)** |

Numerics parity against verified canonical `s1`/`s4096` artifacts on a 4096-token prefill + 16-token decode handoff: `KL = 0.000e+00`, `max_abs = 0.000e+00`, 16/16 exact greedy token match.

## Export Minimal Serve Artifact & Serve (Ollama / OpenAI API)

Export a deduplicated 4-bucket `flagmega.serve-artifact/v1` bundle (`assets/rdata_leading.bin` shared once across `s1`, `s256`, `s1024`, `s4096`; 11 files, ~42.6 GiB; zero Triton, zero JIT) and serve directly with `flagmega serve` (GPU-resident Engram table is auto-enabled on 64+ GiB HIP devices):

```bash
# 1. Export deduplicated 4-bucket C++ serve bundle (11 files total)
python3 -m flagmega artifact export-serve "$OUT_ROOT/s1" \
  --prefill-artifact "$OUT_ROOT/s256" \
  --prefill-artifact "$OUT_ROOT/s1024" \
  --prefill-artifact "$OUT_ROOT/s4096" \
  --output "$OUT_ROOT/serve-bundle"

# 2. Verify detected Ryzen AI Max+ 395 hardware profile
python3 -m flagmega serve --show-hardware --json

# 3. Start Ollama / OpenAI-compatible HTTP server (no env vars needed on 64+ GiB HIP)
python3 -m flagmega serve "$OUT_ROOT/serve-bundle" \
  --checkpoint "$CHECKPOINT" \
  --name qwen4-amd-395

# 4. Publish to Hugging Face (variant branch: amd-ryzen-ai-max-395-int4-gs32)
python3 -m flagmega artifact publish "$OUT_ROOT/serve-bundle" \
  --repo FlagRelease/Qwen4-35B-A3B-FlagMega \
  --hardware amd-ryzen-ai-max-395 \
  --quantization int4-gs32 \
  --model-name Qwen4-35B-A3B-FlagMega \
  --min-vram-gb 48 \
  --no-private
```

Verified end-to-end via `ModelManager.chat` against `FlagRelease/Qwen4-35B-A3B-FlagMega@main/tokenizer` with zero environment variables:
- Short prompt (34 tok, `s256` padded `keep_tokens`): `145.5 ms` prefill, **84.39 tok/s** decode
- Medium prompt (842 tok, `s1024` padded `keep_tokens`): `525.8 ms` prefill (`1,601.3 tok/s`), **83.36 tok/s** decode
- Long prompt (8,360 tok, `2×s4096 + s256 keep_tokens`): `3,531.2 ms` prefill (`2,367.4 tok/s`), **80.68 tok/s** decode
