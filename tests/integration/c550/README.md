# Standalone C550 validation

## CPU only

Use one Python environment with FlagMega's test dependencies and CPU-capable
PyTorch. If using MACA PyTorch, point `MACA_PATH` and the dynamic loader at
the matching MACA SDK rather than the host's default libraries. Hide all devices:

```sh
CUDA_VISIBLE_DEVICES= MACA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= PYTHONPATH=src \
python -m pytest -q -p no:cacheprovider \
    tests/targets/test_metax_*.py tests/passes/tir/test_metax_*.py \
    tests/codegen/triton/test_metax_*.py tests/runtime/test_metax_*.py \
    tests/runtime/test_source_rdata_registered_file_routing.py tests/cli/test_metax_*.py \
    tests/artifacts/test_metax_executable_identity.py tests/integration/c550/test_metax_example_cli.py \
    tests/passes/auto_distributed/test_qwen_packed_projection_cost.py
```

The following optional variables point to external fixtures. No weights,
absolute host paths, or cache directory names are built into these tests.
Leave the variables unset when no fixtures are available; an explicitly empty,
missing or invalid path is a test failure.

| Variable | Fixture |
| --- | --- |
| `FLAGMEGA_C550_STRICT_IR` | Reviewed strict synchronized checkpoint Python IR. |
| `FLAGMEGA_C550_GRAPH_ARTIFACT`, `FLAGMEGA_C550_PREBOUND_ARTIFACT` | Frozen executables for the two modes; set both alongside the strict checkpoint. |
| `FLAGMEGA_COMPACT_344_ARTIFACT`, `FLAGMEGA_COMPACT_316_ARTIFACT` | Strict terminal artifacts with 344 and 316 ordered ordinary launches before compact grouping. Set both. |
| `FLAGMEGA_COMPACT_REGION_TEST_ARTIFACT` | Optional additional compact artifact for forged owner and source checks. |
| `FLAGMEGA_CROSS_FRAME_STRICT_CORPUS` | Strict 288-row checkpoint directory containing `ir/final.py` with compact but without cross-frame rematerialization. |

To compare NV/AMD output against the standalone base, run the same harness for
both trees. Use the same Python interpreter, dependencies and CPU-only settings:

```sh
repo=$PWD
check=$(mktemp -d)
mkdir "$check/base"
git archive 25bce91c | tar -x -C "$check/base"
export CUDA_VISIBLE_DEVICES= MACA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= PYTHONHASHSEED=0
PYTHONPATH="$check/base/src:$check/base" python -B \
    "$repo/tests/integration/c550/compare_backend_outputs.py" "$check/base-out" > "$check/base.sha"
PYTHONPATH="$repo/src:$repo" python -B \
    "$repo/tests/integration/c550/compare_backend_outputs.py" "$check/current-out" > "$check/current.sha"
cmp "$check/base.sha" "$check/current.sha"
diff -qr "$check/base-out" "$check/current-out"
```

This checks CPU-generated IR, combined/split Triton source and full codegen
metadata byte-for-byte for seeded Qwen and BF16 add on NVIDIA SM90 and AMD
GFX1100/GFX1201. It does not require those devices or compile a native image.

## Device opt-in

Run device smoke tests only after reserving an idle C550 under the host's device
lock. Use private cache directories and the matching SDK, Torch and FlagTree.
Set `FLAGMEGA_TEST_C550=1` and `FLAGMEGA_TEST_C550_UUID` to the physical device
UUID without the `GPU-` prefix. Map both `CUDA_VISIBLE_DEVICES` and
`MACA_VISIBLE_DEVICES` to the same single GPU and optionally set
`FLAGMEGA_TEST_C550_REGIONS=1` to exercise the ordinary host region launcher.

```sh
PYTHONPATH=src python -m pytest -q -m gpu tests/integration/c550
```

These are small correctness tests, not benchmarks. For the 28-layer model,
follow the [example](../../../examples/02-qwen3-1.7b/metax-c550-bf16/README.md) and
compare each mode against its corresponding qualified artifact. Check every
logit byte, true token feedback, state, full KV and the untouched complement,
including across a page boundary and after resetting the same request buffers.
Benchmark only after correctness, against the pre-change build on the same card.
