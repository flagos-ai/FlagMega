# Four-row MTP speculative decoding

Run these commands from this example directory after installing FlagTree. CUDA
13.x must provide `nvcc` on `PATH`. The four-row compiler catalog embeds the
native two-column IQ4/Q8 consumer in five projection families. Gate/up retains
the existing Triton implementation; five-row builds retain their existing path.

```sh
python compile.py --checkpoint /path/to/qwen3.8-27b-IQ4_XS.gguf \
  --trial .local/trials/t4 --tokens-per-call 4
python mtp/compare_native.py --output .local/native-bytes.json
python mtp/build_loop.py --checkpoint /path/to/qwen3.8-27b-IQ4_XS.gguf \
  --target .local/trials/t4/artifact --output .local/trials/mtp-k3
python mtp/time_forward_graph.py .local/trials/mtp-k3/target 4 25
python mtp/run_loop.py --prepared .local/trials/mtp-k3 \
  --output .local/results/mtp-k3
```

Stop if the snapshot target's verify median exceeds 39.6 ms. The loop discards
one warmup per prompt and measures two runs, charging the complete generation
wall time over 127 tokens. Stop after the raw prompt if either rate is below
49.5 tok/s. Both chat69 runs must reach 45.5 tok/s. These are acceptance gates;
a build or a byte check alone does not establish the throughput claim.

`prompts.json` pins the raw prompt's 17 tokens and the GGUF chat template's 69
tokens. Every reference stream is fresh plain greedy from the same resident
four-row build, committing one row per forward. No saved generation streams,
runtime kernel installer, or report artifacts are inputs to these commands.

Each step proposes three tokens in scratch draft KV, verifies four target rows,
accepts the matching greedy prefix, and commits `accepted + 1` rows. The target
owns five state snapshots; commit copies integer words into the live slot and
clears rejected target KV rows. The draft reads its committed KV directly during
proposal. Direct KV append consumes verified tokens and preceding target hidden
rows through the unchanged draft's KV-producing programs, without full draft
catch-up forwards. The committed draft KV and proposal scratch KV are separate.

Outputs include raw per-step CUDA event times, complete wall time, stream
identity, finite checks, admission receipts, and memory census. Component means
cover verify, three drafts, direct KV update, commit, acceptance/finite checks,
and host/events. The reported one-draft mean is one third of the complete
proposal graph, including its setup and finite scans. An overshooting final step
is charged fully, with the denominator fixed at 127 delivered tokens.

For a compiler before/after check, `verify_pair.py` accepts two snapshot
artifacts with the same readonly address space. It checks every external tensor
and every snapshot byte before measuring AB/BA pairs on shared resident weights.
It stops at the first candidate median over 39.6 ms.
