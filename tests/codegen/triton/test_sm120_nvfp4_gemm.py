# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from flagmega import ir
from flagmega.evaluator.backends.torch_backend import DictWeightResolver, TorchEvaluator
from flagmega.evaluator.providers.tensors import evaluate_transform_weight_storage
from flagmega.ir.ops.tensors.transform_weight_storage import TransformWeightStorage

BENCHMARK = (Path(__file__).resolve().parents[3] /
             "examples/05-qwen-image-2.1-nvfp4/nvidia-rtx5060ti/benchmark/kernels")


def test_static_nvfp4_packing():
    torch = pytest.importorskip("torch")
    context = SimpleNamespace(torch=torch, as_contiguous=np.ascontiguousarray)
    raw = np.arange(256, dtype=np.uint8)
    swap = SimpleNamespace(attrs={"transform": "swap_nibbles"})
    swapped = TransformWeightStorage.materialize_numpy(swap, (raw,), context)
    assert TransformWeightStorage.numpy_materializable
    np.testing.assert_array_equal(swapped, (raw // 16) + (raw % 16) * 16)
    np.testing.assert_array_equal(evaluate_transform_weight_storage(TransformWeightStorage, swap, (torch.from_numpy(raw),), context), swapped)

    linear = np.arange(256 * 8, dtype=np.int32).reshape(256, 8).astype(np.uint8)
    swizzled = linear.reshape(2, 4, 32, 2, 4).transpose(0, 3, 2, 1, 4).copy().reshape(256, 8)
    node = SimpleNamespace(attrs={"transform": "unswizzle_block_scale", "options": {"rows": 131, "groups": 5}})
    assert TransformWeightStorage.numpy_materializable
    actual = TransformWeightStorage.materialize_numpy(node, (swizzled,), context)
    np.testing.assert_array_equal(actual, linear[:131, :5])
    scale = torch.from_numpy(swizzled).view(torch.float8_e4m3fn)
    np.testing.assert_array_equal(evaluate_transform_weight_storage(TransformWeightStorage, node, (scale,), context), actual)


@pytest.fixture
def graph(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    values = {
        **{f"w{i}": torch.full((72, 64), 0x21 * (i + 1), dtype=torch.uint8) for i in range(3)},
        "s": torch.ones((128, 8), dtype=torch.float32).to(torch.float8_e4m3fn),
        "g": torch.tensor(.25),
        "dense_weight": torch.full((72, 128), .5, dtype=torch.bfloat16),
    }
    checkpoint = tmp_path / "test.safetensors"
    safetensors.save_file(values, checkpoint)

    class Projection(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("bfloat16", (17, 128)), id="x")

            def weight(key, dtype):
                return self.weight(key, ir.tensor_type(dtype, values[key].shape), source=checkpoint.name, key=key)

            s, g = weight("s", "float8_e4m3fn"), weight("g", "float32")
            outputs = [
                ir.F.nn.block_scaled_fp4_matmul(x, weight(f"w{i}", "uint8"), s, g,
                                               swizzled=True, name=f"projection{i}")
                for i in range(3)
            ]
            outputs.append(ir.F.math.matmul(x, weight("dense_weight", "bfloat16"), transpose_b=True))
            self.function("main", (x,), outputs)

    source = tmp_path / "source.py"
    module = Projection(dialect="high_level", stage="imported", entry="main",
                        metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"}).build()
    ir.emit_module(module, source)
    return source, checkpoint, values


def _inprocess_flagmega(*args):
    from contextlib import redirect_stderr, redirect_stdout
    import io

    from flagmega import cli as flagmega_cli

    argv = [*map(str, args), "--json"]
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = flagmega_cli.main(argv)
    assert rc == 0, (argv, out.getvalue(), err.getvalue())


def test_non_sm120_portable_fallback(graph, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARK))
    import projection_artifact
    from projection_artifact import compile_artifact

    monkeypatch.setattr(projection_artifact, "flagmega", _inprocess_flagmega)

    source, checkpoint, _ = graph
    artifact = tmp_path / "sm90"
    compile_artifact(source, checkpoint, artifact, target="nvidia-sm90")
    import json

    manifest = json.loads((artifact / "artifact.json").read_text())
    calls = manifest["codegen"]["runtime_binding"]["call_abi"]["kernel_calls"]
    assert [call["implementation"] for call in calls].count("tir.block_scaled_fp4_matmul.local") == 3
    assert all("nvfp4_" not in call["family"] for call in calls)


@pytest.fixture
def single_row_dense_artifact(tmp_path, capsys):
    import json

    from flagmega import cli

    builder = ir.IRBuilder(dialect="high_level", stage="imported",
                           metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"})
    x = builder.var("x", ir.tensor_type("bfloat16", (1, 1031)), id="x")
    weight = builder.var("w", ir.tensor_type("bfloat16", (37, 1031)), id="w")
    result_type = ir.tensor_type("bfloat16", (1, 37))
    projection = builder.call("math.matmul", (x, weight), result_type,
                              attrs={"transpose_a": False, "transpose_b": True})
    y = builder.call("math.silu", (projection,), result_type)
    builder.function("main", (x, weight), (y,))
    source = ir.emit_module(builder.build(entry="main"), tmp_path / "dense.py")
    artifact = tmp_path / "artifact"

    def cli_json(*args):
        status = cli.main([*map(str, args), "--json"])
        captured = capsys.readouterr()
        assert status == 0, captured
        return json.loads(captured.out)

    cli_json("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli_json("compile", "--input", source, "--target", "nvidia-sm120", "--codegen-backend", "triton",
             "--emit-executable", "--output", artifact)
    cli_json("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir",
             "--expect-dialect", "bufferized_tir")
    manifest = cli_json("artifact", "verify", artifact)["artifact"]
    return artifact, manifest


def test_single_row_matmul_compiles_uneven_tiles(single_row_dense_artifact):
    _, manifest = single_row_dense_artifact
    calls = manifest["codegen"]["runtime_binding"]["call_abi"]["kernel_calls"]
    assert any(call["family"] == "dense_matmul" for call in calls)


@pytest.mark.gpu
def test_single_row_matmul_silu_accuracy(single_row_dense_artifact):
    from flagmega.runtime import load
    from tests.devices import nvidia_capability

    if nvidia_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    torch = pytest.importorskip("torch")
    artifact, _ = single_row_dense_artifact
    generator = torch.Generator(device="cuda").manual_seed(64)
    x = (torch.randint(-8, 9, (1, 1031), device="cuda", generator=generator) / 16).bfloat16()
    w = (torch.randint(-8, 9, (37, 1031), device="cuda", generator=generator) / 16).bfloat16()
    expected = torch.nn.functional.silu(torch.nn.functional.linear(x, w))
    with load(artifact, device="cuda:0") as runtime:
        actual = torch.empty_like(expected)
        runtime.prepare(x, w, output=actual)
        runtime.run_into(actual, x, w)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _producer_data(module, width):
    torch = pytest.importorskip("torch")
    weights = dict(w=torch.full((16, width // 2), 0x21, dtype=torch.uint8),
                   s=torch.ones((16, width // 16)).to(torch.float8_e4m3fn), g=torch.tensor(.25))
    generator = torch.Generator().manual_seed(42)
    inputs = {arg: torch.randn(tuple(dim.fixed_value for dim in module.node_map[arg].type.shape),
                              generator=generator).bfloat16()
              for arg in module.functions[0].parameters}
    return weights, inputs
