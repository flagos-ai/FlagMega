# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import io
import json
import runpy
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from flagmega import cli as flagmega_cli
from flagmega import ir

KERNELS = (Path(__file__).resolve().parents[3] / "examples/04-qwen4-35b-a3b"
           / "nvidia-rtx5060ti-nvfp4/benchmark/kernels")
GRAPHS = runpy.run_path(str(KERNELS / "_prefill_graphs.py"))


def cli(*args):
    argv = [*map(str, args), "--json"]
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = flagmega_cli.main(argv)
    assert rc == 0, (argv, out.getvalue(), err.getvalue())


def compile_graph(path, graph, *, decode=False, weights=None):
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = ir.emit_module(graph, path / "imported.py")
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    artifact = path / "artifact"
    placement = ("--placement", "x=1/b") if decode else ()
    weights_arg = ("--checkpoint", weights) if weights is not None else ()
    cli("compile", "--input", checkpoint, "--target", "nvidia-sm120", "--topology", "nvidia-rtx5060ti",
        *placement, *weights_arg, "--emit-executable", "--output", artifact)
    cli("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    cli("artifact", "verify", artifact)
    return artifact


def _rendered_programs(artifact):
    return "\n".join(source.read_text() for source in sorted((artifact / "program_sources").glob("*.py")))


def _compile_dynamic_slice(tmp_path):
    tokens = ir.DimVar("tokens", 2, 2048)

    class RowSlice(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("float32", (tokens, 3584)))
            sliced = ir.F.tensors.slice(
                x, starts=(512,), ends=(2560,), axes=(1,),
                metadata={"execution_mesh": ir.ExecutionMesh.dynamic().to_data(),
                          "kernel_program_kind": "ordinary"},
            )
            self.function("slice_rows", (x,), (sliced,))
            value = self.input("value", x.type)
            result = ir.F.builtin.call(value, callee="slice_rows", result_type=sliced.type)
            self.function("main", (value,), (result,))

    graph = RowSlice(dialect="high_level", stage="imported", entry="main").build()
    return compile_graph(tmp_path, graph)


def test_dynamic_prefill_slice_uses_wide_ctas(tmp_path):
    artifact = _compile_dynamic_slice(tmp_path)
    kernels = json.loads((artifact / "artifact.json").read_text())["codegen"]["kernels"]
    launch, = kernels
    assert launch["launch_recipe"]["tile_size"] == 1024
    assert launch["grid"] == [4096, 1, 1]
    assert "tl.arange(0, 1024)" in _rendered_programs(artifact)



@pytest.mark.gpu
def test_wide_prefill_slice_preserves_values(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    from flagmega.runtime import load

    with load(_compile_dynamic_slice(tmp_path), device="cuda:0") as runtime:
        for rows in (3, 32, 127, 1024, 2048):
            source = torch.randn(rows, 3584, device="cuda")
            assert torch.equal(runtime.run(source), source[:, 512:2560])
        assert runtime.resource_report["spill_bytes"] == 0
