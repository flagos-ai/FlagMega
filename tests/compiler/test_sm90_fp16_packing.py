# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FP16 packed projection selection and execution on SM90."""

import pytest

from flagmega import ir
from tests.compiler.test_ordinary_decode_regressions import _cli


def _projections(tmp_path, *, rows, runtime_weights, ordinary, qkv=False):
    dtype = ir.DType.FLOAT16
    metadata = {"scope": "text-decoder", "mode": "decode-1", "tokens_per_call": 1} if ordinary and rows == 1 else {}
    domain = {"execution_mesh": ir.ExecutionMesh.fixed((1,)).to_data(),
              "kernel_program_kind": "ordinary"} if ordinary and rows > 1 else {}
    builder = ir.IRBuilder(dialect="high_level", stage="imported", metadata=metadata)
    lhs = builder.var("lhs", ir.tensor_type(dtype, (rows, 1024)), id="lhs")
    parameters = [lhs]

    def weight(name, shape):
        value_type = ir.tensor_type(dtype, shape)
        if runtime_weights:
            value = builder.var(name, value_type, id=name)
            parameters.append(value)
            return value
        return builder.weight(name, value_type, id=name, key=name, source="model.safetensors")

    if qkv:
        widths = (1024, 256, 256)
        rhs = tuple(weight(f"{role}_weight", (1024, width)) for role, width in zip("qkv", widths, strict=True))
        outputs = tuple(
            builder.call("math.matmul", (lhs, value), ir.tensor_type(dtype, (rows, width)),
                         attrs={"transpose_a": False, "transpose_b": False}, id=role, metadata=domain)
            for role, value, width in zip("qkv", rhs, widths, strict=True)
        )
        builder.function("main", parameters, outputs)
        return ir.emit_module(builder.build(entry="main"), tmp_path / "imported.py")

    gate, up = (weight(name, (4096, 1024)) for name in ("gate", "up"))
    result_type = ir.tensor_type(dtype, (rows, 4096))
    projection = builder.call("math.matmul", (lhs, gate), result_type,
                              attrs={"transpose_a": False, "transpose_b": True}, id="projection", metadata=domain)
    up_projection = builder.call("math.matmul", (lhs, up), result_type, id="up_projection",
                                 attrs={"transpose_a": False, "transpose_b": True}, metadata=domain)
    activation = builder.call("math.silu", (projection,), result_type, id="gate_activation", metadata=domain)
    glu = builder.call("math.mul", (activation, up_projection), result_type, id="glu", metadata=domain)
    builder.function("main", parameters, (projection, glu))
    return ir.emit_module(builder.build(entry="main"), tmp_path / "imported.py")


@pytest.mark.parametrize("runtime_weights", (False, True), ids=("checkpoint", "runtime"))
@pytest.mark.parametrize(("rows", "ordinary"), ((1, False), (4, False), (1, True), (4, True)))
@pytest.mark.parametrize("qkv", (False, True), ids=("dense-glu", "qkv"))
def test_sm90_fp16_projections_have_legal_lowering(tmp_path, rows, ordinary, runtime_weights, qkv):
    source = _projections(tmp_path, rows=rows, runtime_weights=runtime_weights, ordinary=ordinary, qkv=qkv)
    target = ("--target", "nvidia-sm90", "--placement", "x=1/b" if ordinary else "x=4/b")
    output = tmp_path / "compiled"
    _cli("compile", "--input", source, *target, "--output", output)
    _cli("artifact", "verify", output)
    result = ir.load_module(output / "ir" / "final.py")
    assert bool(result.metadata.get("single_gpu_ordinary_decode")) == (ordinary and rows == 1)
    expected = {"q", "k", "v"} if qkv else {"projection", "up_projection"}
    projections = {
        point.owner.split(".")[0] for point in result.selection_points
        if point.kind == "tir" and any(candidate.parameters.get("family") == "dense_matmul"
                                       for candidate in point.candidates)
    }
    assert projections == expected
    for point in result.selection_points:
        if point.kind in {"tir", "tir_microkernel"}:
            assert all(not candidate.facts.get("transfer_pipeline") for candidate in point.candidates)


@pytest.mark.gpu
@pytest.mark.parametrize("packed", (True, False), ids=("packed", "logical"))
def test_sm90_fp16_glu_and_matmul_match_torch(tmp_path, packed):
    import torch
    from safetensors.torch import save_file

    from flagmega.runtime import load
    from tests.devices import is_nvidia_sm90

    if not is_nvidia_sm90(0):
        pytest.skip("cuda:0 requires an NVIDIA SM90 GPU")
    source = _projections(tmp_path, rows=1, runtime_weights=not packed, ordinary=not packed)
    target = ("--target", "nvidia-sm90", "--placement", "x=4/b" if packed else "x=1/b")
    # Binary fractions keep the dot products exact independent of reduction order.
    generator = torch.Generator().manual_seed(1729)
    gate, up = (torch.randint(-4, 5, (4096, 1024), generator=generator).half() / scale
                for scale in (64, 32))
    checkpoint_args = ()
    if packed:
        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text("{}")
        save_file({"gate": gate, "up": up}, checkpoint / "model.safetensors")
        checkpoint_args = ("--checkpoint", checkpoint)
    artifact = tmp_path / "artifact"
    _cli("compile", "--input", source, *target, *checkpoint_args, "--emit-executable", "--output", artifact)
    _cli("artifact", "verify", artifact)
    result = ir.load_module(artifact / "ir" / "final.py")
    lhs = (torch.randint(-4, 5, (1, 1024), generator=generator).half() / 16).to("cuda:0")
    gate, up = gate.to("cuda:0"), up.to("cuda:0")
    expected_matmul = lhs @ gate.T
    expected_glu = torch.nn.functional.silu(expected_matmul) * (lhs @ up.T)
    matmul, glu = (torch.empty_like(expected_matmul) for _ in range(2))
    buffers = {"lhs": lhs, "gate": gate, "up": up,
               **dict(zip(result.function_map[result.entry].outputs, (matmul, glu), strict=True))}
    with load(artifact, device="cuda:0") as runtime:
        args = tuple(buffers[spec["value"]] for spec in runtime.external_arguments)
        runtime.prepare(*args)
        runtime.run_into(*args)
    torch.testing.assert_close(glu, expected_glu, rtol=0, atol=0)
    torch.testing.assert_close(matmul, expected_matmul, rtol=0, atol=0)
