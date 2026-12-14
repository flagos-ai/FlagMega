# Qwen3 1.7B BF16 on MetaX C550

The standalone `flagmega` package compiles the model, verifies the ordinary
kernel plan, and emits a `tir_call_graph/v1` artifact. Device execution needs a
separate FlagTree MetaX Triton build (`maca` driver), matching MACA PyTorch and
SDK. The qualified environment used SDK 3.9.0.29, KMD 3.8.1, and MACA PyTorch
2.10.0+metax3.9.0.8. The FlagMega wheel contains neither that stack nor weights;
it does not use `triton.flagmega`.

## Run the strict ordinary-fast recipe

From the repository root, with an installed FlagMega and a local Qwen3-1.7B
checkpoint (`MODEL`):

```sh
RUN=examples/02-qwen3-1.7b/metax-c550-bf16/run.py

# CPU-only compile and emit a Graph-compatible artifact.
CUDA_VISIBLE_DEVICES= MACA_VISIBLE_DEVICES= python "$RUN" \
    --checkpoint "$MODEL" --work-dir "$(mktemp -d)" \
    --preset ordinary-fast --launch-mode graph --compile-only

# Run on one independently reserved C550. Change graph to prebound for no Graph.
FLAGTREE_BACKEND=metax FLAGMEGA_METAX_PIPELINE=generic FLAGMEGA_NUM_STAGES=3 \
python "$RUN" --checkpoint "$MODEL" --work-dir "$(mktemp -d)" \
    --preset ordinary-fast --launch-mode graph --decode-steps 63 --timing-trials 3
```

The example defaults to Graph, a 16×16 block mesh, and the bundled
[26-choice distribution plan](distribution-16x16.json). It sets strict FP on
import before any compiler rewrites. The recipe selects the reviewed K64/N64
tiles and applies the same proven ordinary optimizations in both modes. It fails
rather than silently relaxing the FP contract or substituting the stock plan if
required proofs cannot be established. The qualified 28-layer checkpoint yields
261 ordered model launches and 19 unique entries, all ordinary. Those counts
are results for this input and plan, not configuration constants.

- **`graph`**: `prepare`, then capture the ordinary `run_into` sequence and
  the real 4-byte token feedback copy on the caller's MACA stream. Replay
  the Graph and compare it with eager. The qualified capture had 262 nodes.
- **`prebound`**: emit and verify a noncapturing host region plan. After
  `prepare`, bind once with `runtime.bind_metax_replay(logits, next_token,
  input_ids, state)` inside the current non-default stream. Update the same
  tensors in place. The zero-argument callable submits the prepared ordinary
  kernels on that same stream and thread. It cannot be captured, and a
  launcher failure retires the binding; do not resubmit a partially issued
  step. Drain the stream before releasing resources or preparing again.

The kernel order, launch grids and arguments are shared. Only the prebound
artifact carries a verified noncapture plan; a Graph-compatible artifact
cannot be prebound, and a noncapture artifact cannot be used in Graph capture.
For historical results and scope, see [STATUS.md](STATUS.md).

## Compile or resume outside the example

Bare `--target metax-c550` retains stock ordinary compilation without the fast
recipe. To replay a reviewed strict synchronized checkpoint with its original
placement and selections, run:

```sh
flagmega resume --input "$STRICT_SYNCHRONIZED_IR" --checkpoint "$MODEL" \
    --target metax-c550 --placement yx=16x16/bb \
    --preset ordinary-fast --launch-mode prebound --emit-executable --output "$OUT"
flagmega artifact verify "$OUT"
```

For a final checkpoint, specify the same target, placement, preset and mode
used to build it. Switch modes from `synchronized_tir` or earlier, and switch
tile policy (stock vs fast) before TIR selection. The existing independently
verified 261 artifacts still load without rebuilding.

The equivalent Python entry is:

```python
from flagmega import Compiler, CompileOptions
from flagmega.options import parse_placement
from flagmega.targets.metax import MetaxC550Options

compiler = Compiler(CompileOptions(
    target="metax-c550", codegen_backend="triton",
    placement=parse_placement("yx=16x16/bb"),
    target_options=MetaxC550Options(preset="ordinary-fast", mode="prebound"),
))
```

### Migration from the experimental interface

- For the full strict fast recipe, replace the complete set of block-local,
  sparse-owner, separate-cache-writers, wide-dense, rematerialize, compact,
  cross-frame, and the two K64/N64 research flags with `--preset ordinary-fast`.
  In Python use `target_options=MetaxC550Options(...)`; the individual
  `CompileOptions.metax_*` fields are no longer accepted.
- Replace the example's `--graph` with `--launch-mode graph`; replace both
  `--metax-no-graph-regions` and `--metax-prebound-replay` with
  `--launch-mode prebound`. The example no longer needs `--strict-fp`.
- Partial research configurations are not preset aliases. The old switches
  are rejected rather than approximated. Native/direct/canonical submissions,
  cooperative execution, and abandoned experimental IR options are not part
  of the public ordinary runtime.

[CPU and device validation instructions](../../../tests/integration/c550/README.md)
list the qualification inputs and cross-backend comparison command.
