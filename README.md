# FlagMega

FlagMega is a staged model compiler and runtime for [FlagTree](https://github.com/flagos-ai/FlagTree). It imports a model checkpoint, rewrites the graph, selects distribution and kernel implementations for the target, and plans runtime buffers. It emits Triton kernels that use Triton Language Extensions (TLE) for operations such as synchronization and shared-memory access.

You can inspect or edit the Python IR saved at stage boundaries, replay a compiler stage, and resume compilation from a checkpoint. An executable artifact contains generated kernel source, a manifest, and packed read-only weights.

## Install

Use Linux and Python 3.10–3.12. Install FlagMega from this checkout.

```sh
git clone https://github.com/flagos-ai/FlagMega.git
cd FlagMega
python -m pip install -e .
flagmega --help
```

Install `.[safetensors]` for safetensors checkpoints, `.[gguf]` for GGUF
checkpoints, or `.[chat]` for the Transformers tokenizer used by the chat
helper. Install the PyTorch distribution for your platform separately.

GPU compilation and execution use a matching FlagTree build with TLE. The
reference FlagTree revision is pinned in
[`ci/flagtree-ref.txt`](ci/flagtree-ref.txt) and is currently
[`ab48b423cc`](https://github.com/flagos-ai/FlagTree/commit/ab48b423cc60668e0e8559645947f22a3781be43).
CI builds a wheel for that revision once and reuses it from cache. Use a
wheel built from that revision for your backend, or build it from
source with the matching SDK. For NVIDIA, install FlagTree before installing
FlagMega so the `flagmega` command points at the standalone package.

```sh
git clone https://github.com/flagos-ai/FlagTree.git
git -C FlagTree checkout ab48b423cc60668e0e8559645947f22a3781be43
python -m pip install -r FlagTree/python/requirements.txt
env -u FLAGTREE_BACKEND FLAGTREE_TLE=1 python -m pip install ./FlagTree
# Run from the FlagMega checkout.
python -m pip install -e '.[safetensors]'
```

Use `FLAGTREE_BACKEND=amd` and ROCm PyTorch for the AMD example. NVIDIA
distributed execution requires FlagTree with FlagCX, which in turn requires
the NCCL SDK. See the [FlagTree setup instructions](https://github.com/flagos-ai/FlagTree/tree/ab48b423cc60668e0e8559645947f22a3781be43#readme) for backend build requirements.

## Work with editable IR

This example creates and verifies a small IR checkpoint without a GPU or model
weights.

```sh
python - <<'PY'
from flagmega import ir

builder = ir.IRBuilder(dialect="high_level", stage="imported")
tensor = ir.tensor_type("bfloat16", [1, 128])
x = builder.var("x", tensor, id="x")
y = builder.call("math.silu", [x], tensor, id="y")
builder.function("main", [x], [y])
ir.emit_module(builder.build(entry="main"), "silu.py")
PY

flagmega verify silu.py
flagmega inspect silu.py
```

Use `flagmega import` to create IR from a checkpoint, `flagmega stage` to run one
pass group, and `flagmega resume` to continue from a saved stage.
`flagmega compile --require-adapter-free` checks that packing and distribution
leave no runtime representation adapters. Use `flagmega artifact verify` to
check a compiled artifact before running it on the target.

See the runnable examples for [Llama 3.2 1B on NVIDIA H800](examples/01-llama3.2-1b-bf16/nvidia-h800/README.md)
and [Qwen3 1.7B on AMD RDNA](examples/02-qwen3-1.7b-bf16/amd-rdna/README.md).

## Repository layout

| Directory | Contents |
| --- | --- |
| [`src/flagmega/`](src/flagmega/) | Python package and CLI. Includes checkpoint importers, IR and FTT, compiler passes, target selection, Triton templates, artifact handling, and runtime. |
| [`tests/`](tests/) | Compiler, code generation, runtime, and numerical tests organized by subsystem. |
| [`examples/`](examples/) | Model-specific compilation and execution tutorials. |
| [`skills/flagmega-developer/`](skills/flagmega-developer/) | Developer workflow, profiling references, and workspace tools. |

The Python namespace is `flagmega`. The CLI is also available as
`python -m flagmega`. Generated Python IR and kernels use this namespace.

## Tests

Install test dependencies with `python -m pip install -e '.[test]'`. The full
suite uses PyTorch and, for backend tests, the matching FlagTree build.

```sh
# CPU tests, with GPUs hidden and 32 workers
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m pytest -n 32 --dist worksteal -m 'not gpu and not multi_gpu'

# Single-GPU tests on an idle device
CUDA_VISIBLE_DEVICES=0 python -m pytest -m 'gpu and not multi_gpu'
```

Tests marked `gpu_exclusive` need an idle GPU. Run them serially per GPU.

## Source and license

The initial standalone source comes from
[FlagTree PR #1794](https://github.com/flagos-ai/FlagTree/pull/1794)
at [`784b84e887`](https://github.com/flagos-ai/FlagTree/commit/784b84e887af290cf982a8142672f69e4638a0db).
FlagMega is licensed under the [Apache License 2.0](LICENSE).
