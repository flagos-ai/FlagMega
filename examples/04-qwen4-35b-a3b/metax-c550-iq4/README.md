# Qwen4-35B-A3B-UD-IQ4_XS on MetaX C550

This example compiles batch-one Qwen4 decode from the two original split GGUF
files. Obtain the `UD-IQ4_XS` shards from the model publisher and keep them in
the same directory. Run the commands from the FlagMega repository root; see the
[example index](../../README.md) for general installation guidance.

## Environment

Use Python 3.10, MACA SDK **3.9.0.29**, MetaX PyTorch, and a matching FlagTree
Triton build with TLE enabled. Activate the environment containing PyTorch and
FlagTree before installing FlagMega. Set the device masks to the physical index
of your leased C550; the example assumes index `0`.

```sh
export MACA_PATH=/path/to/maca-3.9.0
export MACA_HOME="$MACA_PATH"
export PATH="$MACA_PATH/bin:$MACA_PATH/mxgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export FLAGTREE_BACKEND=metax
export CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0
python -m pip install -e .
```

The package ships preassembled native helpers. To regenerate them after editing
[the base LLVM IR](../../../src/flagmega/codegen/triton/formats/metax/metax_iq4_byteperm.ll) or
[the three-BYTEPERM LLVM IR](../../../src/flagmega/codegen/triton/formats/metax/metax_iq4_byteperm3.ll),
use the assembler bundled with the same SDK:

```sh
TRITON_SRC=src/flagmega/codegen/triton/formats/metax
for name in metax_iq4_byteperm metax_iq4_byteperm3; do
    "$MACA_PATH/mxgpu_llvm/bin/llvm-as" "$TRITON_SRC/$name.ll" -o "$TRITON_SRC/$name.bc"
done
```

## Compile and verify the artifacts

```sh
GGUF_DIR=/path/to/Qwen4-35B-A3B-UD-IQ4_XS/UD-IQ4_XS
WORK_DIR="$HOME/flagmega-qwen4-c550"
export TMPDIR="$WORK_DIR/tmp" TRITON_CACHE_DIR="$WORK_DIR/triton-cache"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"

flagmega compile --model "$GGUF_DIR" --target metax-c550 \
    --codegen-backend triton-tle --qwen4-draft-steps 2 --context 512 \
    --emit-executable --no-rdata-cache --output "$WORK_DIR/k2"
flagmega compile --model "$GGUF_DIR" --target metax-c550 \
    --codegen-backend triton-tle --qwen4-draft-steps 0 --context 512 \
    --emit-executable --no-rdata-cache --output "$WORK_DIR/m1"

flagmega artifact verify "$WORK_DIR/k2"
flagmega artifact verify "$WORK_DIR/m1"
```

`K=2` builds a speculative round with a three-token verifier (`M=3`). The
`M=1` build uses the independent one-token target graph. Artifact verification
checks the saved package; it does not run GPU correctness or timing tests.

## Run the speculative decoder

Give the runtime token IDs from the model's tokenizer. This smoke test uses a
fixed prompt and compares one eager round with a MACA Graph replay after reset.

```sh
python - "$WORK_DIR/k2" <<'PYTHON'
import sys

from flagmega.models.qwen4 import Qwen4SpeculativeRuntime

model = Qwen4SpeculativeRuntime(sys.argv[1], device="cuda:0")
model.capture()


def decode(eager):
    model.reset()
    model.prefill([760, 6511, 9523, 369, 264])
    tokens, count = model.step(budget=1, eager=eager)
    model.stream.synchronize()
    return tokens[:count.item()].tolist()


result = decode(eager=False)
assert result == decode(eager=True) == [303]
print("Next token IDs:", result)
PYTHON
```

The canonical schedule measured **237.94 accepted tok/s** on C550 before
renaming the native helpers, and **237.73 accepted tok/s** in the guarded rerun
on a second C550. Both figures are medians of five Cold-63 trials, excluding
prompt prefill. The **302.5 tok/s** target has not been met. The one-round
smoke test above is not a throughput benchmark.
