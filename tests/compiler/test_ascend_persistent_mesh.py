# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib
import json
from pathlib import Path
import sys

import pytest

from flagmega import ir


@pytest.fixture(scope="module")
def bench():
    kernels = Path(__file__).resolve().parents[2] / (
        "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels"
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(kernels))
        return importlib.import_module("bench_s2_g003_unit1_persistent_mesh")


@pytest.mark.full_model
@pytest.mark.parametrize("left_rows,right_rows", ((1, 4), (4, 4)))
def test_ascend_independent_gemv_tasks_share_launch(tmp_path, bench, left_rows, right_rows):
    from contextlib import ExitStack

    torch = pytest.importorskip("torch")
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("float32", (1, 96)), id="x")
    inputs, outputs = [x], []
    data = {"x": torch.randn((3, 1, 96))}
    for name, rows in (("left", left_rows), ("right", right_rows)):
        weight = builder.var(name, ir.tensor_type("float32", (rows, 96)), id=name)
        inputs.append(weight)
        data[name] = torch.randn((3, rows, 96))
        prepared = ir.get_definition("math.matmul").prepare((x, weight), {"transpose_b": True, "round_product": True})
        outputs.append(builder.call("math.matmul", prepared.inputs, prepared.result_type, id=f"{name}_out",
                                    attrs=prepared.attrs, effect=prepared.effect,
                                    metadata={"kernel_num_warps": 4,
                                              "execution_mesh": ir.ExecutionMesh.fixed((1,)).to_data()}))
    builder.function("main", tuple(inputs), tuple(outputs))
    source = ir.emit_module(builder.build(entry="main"), tmp_path / "imported.py")
    (tmp_path / "config.json").write_text("{}\n")
    from safetensors.torch import save_file
    save_file({"unused": torch.zeros(1)}, tmp_path / "model.safetensors")
    artifact = bench.compile_artifact(tmp_path / "build", (sys.executable, "-m", "flagmega"), source, tmp_path)
    codegen = json.loads((artifact / "artifact.json").read_text())["codegen"]
    grouped, = codegen["kernels"]
    assert grouped["calls"] == ["left_out", "right_out"]
    assert grouped["grid"] == [4, 1, 1]
    assert not grouped["requires_grid_wide_sync"]
    source = (artifact / "program_sources" / f'{grouped["entry_symbol"]}.py').read_text()
    assert "sync_block_all" not in source and "debug_barrier" not in source
    assert ("if _flagmega_task_index < 1:" in source) == (left_rows == 1)

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Compiler and artifact verification passed. Replay requires an Ascend NPU.")
    torch.npu.set_device(0)
    with ExitStack() as stack:
        graph, tensors, results = bench.prepare(artifact, data, stack)
        for i in range(3):
            for name, tensor in tensors.items():
                tensor.copy_(data[name][i])
            for result in results:
                result.fill_(float("nan"))
            graph.replay()
            for result, name in zip(results, ("left", "right"), strict=True):
                expected = data["x"][i] @ data[name][i].T
                torch.testing.assert_close(result.cpu(), expected, atol=5e-5, rtol=1e-5)
