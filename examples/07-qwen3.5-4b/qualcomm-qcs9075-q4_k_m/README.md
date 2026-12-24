# Qwen3.5-4B Q4_K_M (and Q8_0) on Qualcomm QCS9075 (Hexagon v73 cDSP)

The whole model runs on the Hexagon cDSP: every decoder layer, the embedding and the LM head, for decode
(one token per call) and for prefill (chunks of up to 320 tokens per call). The host CPU only loops over tokens.
Q4_K_M (`W4A16`) is the primary cataloged checkpoint for this example; Q8_0 (`W8A16`) is documented alongside it.
Both formats are read straight from the official GGUF files without conversion:

| Format | GGUF | Weights | Decode activations | Prefill activations |
| --- | --- | --- | --- | --- |
| **W4A16** (primary) | `Qwen3.5-4B-Q4_K_M.gguf` | Q4_K / Q5_K / Q6_K / Q8_0 mix | int16 per 32, HVX | FP16 on HMX |
| **W8A16** | `Qwen3.5-4B-Q8_0.gguf` | Q8_0 (int8, one scale per 32) | int16 per 32, HVX | FP16 on HMX |

W8A8 (int8 activations into the HMX integer path) is not supported.

## Accepted results

QCS9075 board (Radxa Linux aarch64 image, Hexagon SDK 6.5.0.0), against upstream llama.cpp `e8906e6` with its
Hexagon backend (all layers on HTP0-2). Both sides without a CPU PM QoS request (180 s cooldown between runs,
one cDSP process at a time). Measured 2026-12-24 (`08:12:46Z..08:38:14Z`) on fresh builds compiled from pinned
FlagMega revision `3c73cb7` (`src/flagmega`, `src/flagmega/runtime/device/hexagon_host/transport`, and
`benchmark.py --llama-json`, `inputs_identical=True` for both formats, warmup finite-logits check enabled).
The summary index is in [`benchmark/qwen3.5-qcs9075-replay.json`](benchmark/qwen3.5-qcs9075-replay.json) and the
four verbatim original tool outputs (recorded `input_tokens`, `tokens`, and per-step `latency_ms`) are checked in
alongside it: [`benchmark/lp-w4a16.json`](benchmark/lp-w4a16.json),
[`benchmark/w4a16.json`](benchmark/w4a16.json), [`benchmark/lp-w8a16.json`](benchmark/lp-w8a16.json), and
[`benchmark/w8a16.json`](benchmark/w8a16.json):

| Format | Decode, FlagMega `3c73cb7` (median; 3 runs) | Decode, llama.cpp `e8906e6` (median; 3 runs) | Speedup | Prefill 288 / 960 / 2304 tokens, FlagMega |
| --- | ---: | ---: | ---: | ---: |
| W4A16 (Q4_K_M) | **63.61 ms/token** (15.72 tok/s; `63.74`, `63.49`, `63.58`) | 99.58 ms/token (10.04 tok/s; `99.80`, `99.80`, `98.39`) | **1.57x** | 568.8 / 565.2 / 559.7 tok/s |
| W8A16 (Q8_0) | **93.96 ms/token** (10.64 tok/s; `93.71`, `93.91`, `94.57`) | 119.24 ms/token (8.39 tok/s; `118.93`, `118.76`, `119.65`) | **1.27x** | 564.2 / 564.3 / 558.8 tok/s |

Both formats replay llama.cpp's exact 64 input tokens (`inputs_identical = True`): W4A16 matches 62/64 next-token
predictions (steps 11 and 16 differ; `first_diff_vs_llama = 11`) and W8A16 matches 63/64 next-token predictions
(step 11 differs; `first_diff_vs_llama = 11`; see the precision table below). Per-run prefill samples (`tok/s`,
3 runs): W4A16 288 `[568.8, 569.1, 567.2]`, 960 `[565.0, 565.2, 565.9]`, 2304 `[560.3, 559.7, 558.8]`; W8A16
288 `[564.3, 563.3, 564.2]`, 960 `[564.0, 564.3, 564.9]`, 2304 `[558.8, 558.8, 557.8]`.

Decode is timed the same way on both sides: one step = one token through the model plus the greedy token back on
the host (`benchmark.py` and `llama/llama_performance.cpp`), 64 steps from an empty context with the same input
tokens, 3 timed repeats after an untimed one, the median of all 192 timed steps.

### Figures and raw benchmark data

The summary index and all four verbatim original outputs for both `Q4_K_M` and `Q8_0` (`FlagMega 3c73cb7` vs
`llama.cpp e8906e6`) are checked in under `benchmark/`:

- [`benchmark/qwen3.5-qcs9075-replay.json`](benchmark/qwen3.5-qcs9075-replay.json) (SHA-256: `af12bb12099eb2f8cebc25bf19ea214b9095cf0ca8ee59b521c9c5d43cec0012`)
- [`benchmark/lp-w4a16.json`](benchmark/lp-w4a16.json) (SHA-256: `ca4456c29cb3b424c9655f6fb01417d78ffd3c628cf15f4d41b0edb25ee902c6`)
- [`benchmark/w4a16.json`](benchmark/w4a16.json) (SHA-256: `76c76d1085096bdf9b177e1abe811b78c6cacc791eada2bae0bd39d9e40aabe1`)
- [`benchmark/lp-w8a16.json`](benchmark/lp-w8a16.json) (SHA-256: `99e0335544d77b128ae6d61ba3d754a1b35c3517b626a6b95568fb0bc383a405`)
- [`benchmark/w8a16.json`](benchmark/w8a16.json) (SHA-256: `bf55a21e9b244b34d850011a43a11b6fa9517ebd31062428b4d7350dcc971ce2`)

To regenerate the provenance-bound figure input (`figures/sources/qwen3.5-qcs9075-decode.json`) and SVG via
`flagmega.optimize.render.workspace` from the repository root:

```sh
python examples/07-qwen3.5-4b/qualcomm-qcs9075-q4_k_m/render_figures.py
# Or re-render the generated source directly:
flagmega opt figures render \
  --source examples/07-qwen3.5-4b/qualcomm-qcs9075-q4_k_m/figures/sources/qwen3.5-qcs9075-decode.json \
  --output examples/07-qwen3.5-4b/qualcomm-qcs9075-q4_k_m/figures/qwen3.5-qcs9075-decode.svg
```

*Qwen3.5-4B decode latency on QCS9075 (Hexagon v73, 64-step `benchmark.py --llama-json` input replay on 2026-12-24, FlagMega `3c73cb7` vs `llama.cpp e8906e6` `HTP0-2`; W4A16 matches 62/64 outputs and W8A16 matches 63/64 outputs, both with first diff at step 11):*

![Qwen3.5-4B decode latency on QCS9075](figures/qwen3.5-qcs9075-decode.svg)

Precision against llama.cpp Hexagon (`dump_logits.py`, `llama/dumplogits.cpp`, `compare_logits.py`): next-token
logits of the same 355 tokens of English text (the "How it runs" section of this page), one decode step per
token on both sides:

| Format | PPL, llama.cpp Hexagon | PPL, FlagMega | KL mean / p99 / max vs llama.cpp | Top-1 agreement |
| --- | ---: | ---: | --- | ---: |
| W8A16 (Q8_0) | 38.86 | 38.64 | 1.29e-3 / 1.24e-2 / 5.62e-2 | 347 / 354 |
| W4A16 (Q4_K_M) | 38.75 | 38.63 | 7.8e-4 / 4.1e-3 / 1.47e-2 | 350 / 354 |

The two sides do not compute the same arithmetic: in decode llama.cpp rounds the activations to int8 per 32
values for its HVX dot products, FlagMega to int16 per 32. How much of the KL each difference accounts for was
not measured.

## Exploratory long-context measurements (non-headline)

> These long-context numbers are **exploratory, non-headline measurements**: each setting was run once (not
> repeated `>= 2` times) and the two sides used different prompt contents (FlagMega a fixed token-id sequence,
> llama.cpp repeated text). Per [Benchmarking](../../../docs/guides/benchmarking.md), repeat these with matched
> prompts and multiple timed runs before using them in a headline comparison.

A build with `--num-blocks 72` (18432 tokens of KV) prefills a prompt of 4K, 8K or 16K tokens (`long_context.py`),
then decodes 64 tokens; llama.cpp runs its long-prompt benchmark (all layers on HTP0-2):

| Format | Prompt | Prefill, FlagMega | Decode, FlagMega | Decode, llama.cpp Hexagon | Exploratory ratio | Decode, FlagMega before (per-head HVX attention) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 4K | 503 tok/s | **106.6 ms** | failed (`fastrpc_mmap`) | — | 129.4 ms |
| W8A16 | 8K | 473 tok/s | **110.3 ms** | 133.4 ms | 1.21x | 164.3 ms |
| W8A16 | 16K | 428 tok/s | **123.9 ms** | 139.2 ms | 1.12x | 234.9 ms |
| W4A16 | 4K | 498 tok/s | **75.0 ms** | 106.2 ms | 1.42x | — |
| W4A16 | 8K | 468 tok/s | **80.0 ms** | 110.0 ms | 1.38x | — |
| W4A16 | 16K | 424 tok/s | **91.6 ms** | 119.2 ms | 1.30x | — |

llama.cpp prefilled 435 / 396 tok/s (Q8_0, 8K / 16K) and 455 / 432 / 395 tok/s (Q4_K_M); its Q8_0 run at 4K stopped
when mapping a 675 MB buffer failed.

From 1024 tokens of context, decode attention runs on HMX (`attention_decode_hmx.h`): per KV head, its query
heads are the rows of `S^T = K Q^T` and `P V` over the paged cache in chunks of 256 keys, the K/V rows staged into
VTCM by 2D UDMA, the softmax in FP32 (Q and P in FP16, as the prefill path). Per attention layer of Qwen3.6-35B-A3B
(16 query / 2 KV heads, head_dim 256) on synthetic KV: 0.47 / 0.80 / 1.47 ms at 4K / 8K / 16K tokens, against
3.96 / 7.89 / 15.9 ms for the per-head HVX kernel used below 1024 tokens (`FTT_ATTN_DECODE_HMX_MIN`). The generated
tokens of the 64-step runs above are the same with either kernel.
Precision at 4K (Qwen3.6-35B-A3B, 4096 tokens of natural English text, then 16 generated tokens, next-token logits
against llama.cpp Hexagon): KL mean 1.07e-3 (max 4.7e-3, top-1 17/17) with the HMX kernel, 1.10e-3 (max 5.7e-3, 17/17)
with the HVX kernel.

## How it runs

```
             host (aarch64 Linux)                        cDSP (one FastRPC session per part)
 token ──► HexagonPipelineBackend ──► part 0: layers 0-9   + embedding    (decode program or prefill program N)
                                      part 1: layers 10-21
                                      part 2: layers 22-31 + norm + LM head + greedy token ──► token / logits
```

* One cDSP session maps at most ~1.9 GB in one buffer and ~3.5 GB in total (32-bit DSP addresses), so the
  4B model is split into three parts, one session each (`build.py --parts`).
* Each part is one *program library*: program 0 is the decode program, program 1 + k the prefill program of
  the k-th chunk size. All programs of a part share its weights (one `rdata` image) and its KV/GDN state.
* Each program is a FlagMega megakernel: one DSP entry runs all of the part's layers, operator after operator,
  without returning to the host. The operators are the hand-written HVX/HMX kernels under
  `src/flagmega/codegen/cpp/ftt/include/ftt/arch/hexagon/`; the compiler picks the kernels, fixes
  shapes and quantization formats as template parameters, and lays out every buffer.
* A prompt runs as the largest prefill chunks that fit (padded where that is cheaper), its last chunk ending in
  the next-token logits; then one decode call per generated token.

## 1. Host setup (x86_64 Linux)

* Hexagon SDK 6.5.0.0 and Hexagon Tools 19.0.02 (`hexagon-clang --version`: QuIC LLVM Hexagon Clang 19.0.02).
* The HexKL add-on (`hexkl_addon`), for the HMX prefill kernels. Without it the build succeeds but prefill falls
  back to a scalar path.
* `aarch64-linux-gnu-gcc` (the AP side of the FastRPC transport).
* Python 3.11 with `torch` (CPU), `numpy`, `ortools==9.10.4067`, and llama.cpp's `gguf-py` on `PYTHONPATH`.
* FlagMega runs from the source tree: put this checkout's `src` on `PYTHONPATH` (the Hexagon C++ backend needs
  no FlagTree/Triton build).

```sh
export HEXAGON_SDK_ROOT=/path/to/Hexagon_SDK/6.5.0.0
export HEXAGON_TOOLS_ROOT=/path/to/HEXAGON_Tools/19.0.02/Tools
export HEXKL_ROOT=/path/to/hexkl_addon
export LD_LIBRARY_PATH=$HEXAGON_TOOLS_ROOT/lib
FLAGMEGA=/path/to/FlagMega
export PYTHONPATH=$FLAGMEGA/src:/path/to/llama.cpp/gguf-py
TUTORIAL=$FLAGMEGA/examples/07-qwen3.5-4b/qualcomm-qcs9075-q4_k_m
```

## 2. Build the FastRPC transport (once)

```sh
$FLAGMEGA/src/flagmega/runtime/device/hexagon_host/transport/build.sh ~/fm-transport
# ~/fm-transport/libhexagon_buffer_runner_skel.so   DSP side
# ~/fm-transport/libflagmega_hexagon_host.so        AP side
```

## 3. Build and verify the model artifacts

```sh
python $TUTORIAL/build.py --gguf Qwen3.5-4B-Q4_K_M.gguf --out ~/q35-4b-w4a16
python $TUTORIAL/build.py --gguf Qwen3.5-4B-Q8_0.gguf   --out ~/q35-4b-w8a16
```

Verify every compiled decode and prefill part artifact (including all prefill sizes used by `benchmark.py`) before
copying the builds to the board:

```sh
for b in ~/q35-4b-w4a16 ~/q35-4b-w8a16; do
    for d in "$b"/decode-s{0,1,2} "$b"/prefill*-s{0,1,2}; do
        python -m flagmega artifact verify "$d" --json
    done
done
```

Each build writes `decode-s{0,1,2}` and `prefill{N}-s{0,1,2}` for N in `--prefill-sizes`
(default 320, 288, ..., 16, 8: 12 HMX prefill sizes; `hexagon-prefill-fp16-softmax` / `online_fp16` targets HMX
prefill chunks of at least 8 tokens, while shorter prompt remainders run via decode), then the three program
libraries into `prefill320-s{0,1,2}/`.
On the reference host (16 cores, `--jobs 2`) a build took 50-75 minutes and takes 3.6 GB (W4A16) or 5.2 GB (W8A16) on
disk; peak use is a few GB more while artifacts wait for their weights to be linked.
`--num-blocks` sets the KV capacity in blocks of 256 tokens (default 16 = 4096 tokens).

## 4. Board setup

Python 3.12 with `torch` (CPU), `numpy`, `tokenizers`, `jinja2` and `ortools==9.10.4067`; FlagMega as on the
host (only the Python package is needed, no Hexagon tools). Copy the transport, the builds (`tar` keeps the hard
links between identical weight images), the GGUF files (referenced in place by each build's
`assets/rdata.index.json`), and the tokenizer files of the HF checkpoint `Qwen/Qwen3.5-4B`
(`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `config.json`):

```sh
BOARD=user@board; DIR=/data/fm     # any directory on the board's NVMe
ssh $BOARD "mkdir -p $DIR/pylib $DIR/transport $DIR/tokenizer"
tar -C $FLAGMEGA/src -cf - --exclude=__pycache__ flagmega | ssh $BOARD "tar -C $DIR/pylib -xf -"
scp ~/fm-transport/*.so $BOARD:$DIR/transport/
scp Qwen3.5-4B-Q4_K_M.gguf Qwen3.5-4B-Q8_0.gguf $BOARD:$DIR/
scp /path/to/Qwen3.5-4B/{tokenizer.json,tokenizer_config.json,chat_template.jinja,config.json} $BOARD:$DIR/tokenizer/
tar -C ~ -cf - q35-4b-w4a16 q35-4b-w8a16 | ssh $BOARD "tar -C $DIR -xf -"
scp $TUTORIAL/*.py $BOARD:$DIR/
```

On the board, before every run (set `FLAGMEGA_SOURCE_PATH` to the directory holding the transferred GGUF files):

```sh
cd $DIR
export PYTHONPATH=$DIR/pylib
export FLAGMEGA_SOURCE_PATH=$DIR
export FLAGMEGA_HEXAGON_HOST_LIBRARY=$DIR/transport/libflagmega_hexagon_host.so
export ADSP_LIBRARY_PATH="$DIR/transport;/usr/lib/rfsa/adsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp"
```

Verify all transferred decode and prefill artifacts on the board for both Q4_K_M (primary) and Q8_0, then run a
finite-logits single-step decode check (wait ~3 minutes between the two cDSP runs):

```sh
for b in q35-4b-w4a16 q35-4b-w8a16; do
    for d in "$b"/decode-s{0,1,2} "$b"/prefill*-s{0,1,2}; do
        python -m flagmega artifact verify "$d" --json
    done
done
# Primary Q4_K_M finite-logits decode check:
python -c "import torch; from pipeline import open_build; b = open_build('q35-4b-w4a16', prefill=False); b.append(1); assert bool(torch.isfinite(b.logits).all()), 'non-finite logits'; print('ok w4a16 top1:', b.sample(), 'shape:', tuple(b.logits.shape)); b.close()"
# Wait ~180 s before opening the next cDSP process; Q8_0 finite-logits decode check:
python -c "import torch; from pipeline import open_build; b = open_build('q35-4b-w8a16', prefill=False); b.append(1); assert bool(torch.isfinite(b.logits).all()), 'non-finite logits'; print('ok w8a16 top1:', b.sample(), 'shape:', tuple(b.logits.shape)); b.close()"
```

Leave about three minutes between two processes that open cDSP sessions (FlagMega or llama.cpp): starting the
next one sooner has reset this board.

## 5. Chat

```sh
B=q35-4b-w4a16   # primary Q4_K_M (or q35-4b-w8a16 for Q8_0)
python chat.py --artifact $B/decode-s0,$B/decode-s1,$B/decode-s2 \
    --prefill-artifact $B/prefill320-s0,$B/prefill320-s1,$B/prefill320-s2 \
    --checkpoint tokenizer -p "用三句话介绍一下长城。" -n 128
```

`chat.py` is FlagMega's chat CLI (`flagmega.serving.chat_cli`) with a tokenizer that needs no
`transformers`; `-i` continues the conversation. The chat CLI takes one prefill size (`prefill320`, the one
holding the libraries); `benchmark.py` uses all of them.

## 6. Speed

Exact benchmark commands (run on the board after sourcing the environment in step 4):

```sh
python benchmark.py q35-4b-w8a16 --out w8a16.json      # decode 64 steps (3 timed repeats) + prefill 288 / 960 / 2304
python benchmark.py q35-4b-w4a16 --out w4a16.json
```

When `--llama-json` is passed, `benchmark.py` decodes the exact `input_tokens` sequence recorded by
`llama-performance` (both when `prompt_token_count > 0` and when `prompt_token_count == 0`), verifies that
warmup decode logits are finite, checks token determinism across all timed repeats, and writes both aggregate
medians (`decode_median_ms`, `prefill_tok_s`) and per-run values (`decode_run_median_ms`, `prefill_runs_tok_s`)
into `--out`:

```sh
python benchmark.py q35-4b-w8a16 --llama-json lp-w8a16.json --out w8a16.json
python benchmark.py q35-4b-w4a16 --llama-json lp-w4a16.json --out w4a16.json
```

Historical note (pre-PR 2026-11-30 compiled builds, superseded by the `3c73cb7` table at the top): the earlier
prebuilt 2026-11-30 board artifacts (`tut-q4` / `tut-q8`, old `triton.flagmega` package lineage) measured
`68.0 vs 97.9 ms/token` (`1.44x`) on W4A16 and `94.5 vs 113.6 ms/token` (`1.20x`) on W8A16 on 2026-11-30, and
`65.97 vs 96.38 ms/token` (`1.46x`) on W4A16 and `97.90 vs 113.80 ms/token` (`1.16x`) on W8A16 when replayed on
2026-12-23.

llama.cpp reference: upstream llama.cpp `e8906e6` built for the board with its Hexagon backend
(`docs/backend/snapdragon`; v73 skel), then the two tools of `llama/` against that package:

```sh
clang++ --target=aarch64-linux-gnu -O3 -std=c++17 llama/llama_performance.cpp -Iinclude -Iggml/include \
    -Lpkg-linux/lib -lllama -o pkg-linux/bin/llama-performance
# on the board, from the llama.cpp package directory:
export LD_LIBRARY_PATH=pkg-linux/lib ADSP_LIBRARY_PATH="pkg-linux/lib;/usr/lib/rfsa/adsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp"
export GGML_HEXAGON_DEVICES=3 GGML_HEXAGON_VMEM=2200M GGML_HEXAGON_MBUF=256M,512M LP_KV=f16
pkg-linux/bin/llama-performance Qwen3.5-4B-Q8_0.gguf 64 3 1 > lp-w8a16.json
pkg-linux/bin/llama-performance Qwen3.5-4B-Q4_K_M.gguf 64 3 1 > lp-w4a16.json
python $DIR/llama_summary.py lp-w8a16.json
python $DIR/llama_summary.py lp-w4a16.json
```

The `GGML_HEXAGON_*` settings keep llama.cpp's buffers inside the board's per-mapping limit; `LP_KV=f16`
because the Hexagon backend cannot store a BF16 KV cache. `benchmark.py --llama-json lp-w8a16.json` decodes the
same input tokens and reports the first generated token that differs from llama.cpp's.

Long contexts (a `--num-blocks 72` build). Build it with fewer prefill sizes: the W8A16 third part maps 1.86 GB of
weights in one buffer, and with all 12 prefill programs its library leaves too little of the session's address space
for it (`Hexagon dmabuf allocation of 1858942976 bytes failed`):

```sh
python $TUTORIAL/build.py --gguf Qwen3.5-4B-Q8_0.gguf --out ~/q35-4b-w8a16-18k --num-blocks 72 \
    --prefill-sizes 320,256,64,32,8
python long_context.py q35-4b-w8a16-18k --lengths 4096,8192,16384 --out long.json
```

## 7. Precision against llama.cpp Hexagon

Both sides compute next-token logits of the same token sequence, one decode step per token from an empty
context; `compare_logits.py` reports the perplexity of each and the KL divergence and top-1 agreement against
llama.cpp:

```sh
# llama.cpp (board, llama.cpp package directory; DUMP_HTP=1 = Hexagon backend)
g++ -O2 -std=c++17 -Ipkg-linux/include llama/dumplogits.cpp -Lpkg-linux/lib -lllama -lggml -lggml-base -o dumplogits
pkg-linux/bin/llama-tokenize -m Qwen3.5-4B-Q8_0.gguf -f text.txt --ids --log-disable | tail -1 \
    | tr -c '0-9\n' ' ' | tr -s ' ' > tokens.txt     # "[1, 2, ...]" -> "1 2 ..." (dumplogits reads plain ids)
DUMP_HTP=1 ./dumplogits Qwen3.5-4B-Q8_0.gguf llama-htp.bin N 8 1 0 tokens.txt
# FlagMega (board, $DIR)
python dump_logits.py q35-4b-w8a16 tokens.txt fm.npy --count N
python compare_logits.py tokens.txt llama-htp.bin fm.npy
```

## Files

| File | Where | What |
| --- | --- | --- |
| `build.py` | host | import + compile + artifacts of every part and chunk size, program libraries |
| `build_ggml.py` | host | Qwen3.5 v73 wrapper exporting chunked libraries and manifests for `ggml-flagos` |
| `pipeline.py` | board | opens a build as one `HexagonPipelineBackend` (decode parts + every prefill set) |
| `chat.py` | board | FlagMega chat CLI with a `tokenizers` tokenizer |
| `benchmark.py` | board | decode (llama_performance timing) and prefill speed |
| `long_context.py` | board | exploratory prefill and decode speed after 4K / 8K / 16K-token prompts |
| `dump_logits.py`, `compare_logits.py` | board | precision against llama.cpp |
| `llama/llama_performance.cpp`, `llama/dumplogits.cpp`, `llama_summary.py` | board | the llama.cpp side |
| `render_figures.py`, `benchmark/`, `figures/` | host | pinned raw replay JSON (`benchmark/`), render script, and reproducible SVG (`figures/`) |
