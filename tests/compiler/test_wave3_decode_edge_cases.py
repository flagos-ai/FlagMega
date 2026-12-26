# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Editable decode boundaries and low-precision projection contracts on SM90."""

from dataclasses import replace

import pytest

from flagmega import ir
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.runtime.states.paged_attention import create_paged_attention_state
from tests.compiler.test_ordinary_decode_regressions import _cli


TARGET = ("--target", "nvidia-sm90", "--placement", "x=1/b")
DECODE = {"scope": "text-decoder", "mode": "decode-1", "tokens_per_call": 1}
LOW_PRECISION = (ir.DType.BFLOAT16, ir.DType.FLOAT16)


def _attention(dtype):
    config = PagedAttentionStateConfig(1, 2, 64, block_size=64, num_blocks=8, cache_dtype=dtype)

    class Decode(ir.Module):
        def forward(self):
            query = self.input("query", ir.tensor_type(dtype, (1, 4, 64)), id="query")
            state = self.input("state", config.ref_type, id="state")
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            attention = ir.F.nn.paged_attention(
                query, state, layer, layout=("seq", "head", "dim"), scale=0.125,
                hidden_size=256, name="attention",
            )
            value = self.input("value", ir.tensor_type(dtype, (1, 128)), id="value")
            weight = self.input("weight", ir.tensor_type(dtype, (128, 128)), id="weight")
            projection = ir.F.math.matmul(value, weight, transpose_b=True, name="projection")
            self.function("main", (query, state, value, weight), (attention, projection))

    return Decode(dialect="high_level", stage="imported", entry="main", metadata=DECODE).build(), config


def _propose_vectorization(source, tmp_path, target=TARGET):
    imported = ir.emit_module(source, tmp_path / "imported.py")
    proposed = tmp_path / "vectorization"
    _cli("compile", "--input", imported, *target, "--stop-after", "plan-layout", "--output", proposed)
    path = proposed / "ir" / "final.py"
    _cli("verify", path, "--expect-stage", "plan-layout", "--expect-dialect", "high_level")
    return path


def _decompose(path, tmp_path, target=TARGET):
    output = tmp_path / "distributed"
    _cli("resume", "--input", path, *target, "--stop-after", "distribute", "--output", output)
    return output / "ir" / "final.py"


def _resume(path, tmp_path, *options):
    artifact = tmp_path / "artifact"
    _cli("resume", "--input", path, *TARGET, *options, "--emit-executable", "--output", artifact)
    _cli("artifact", "verify", artifact)
    assert (artifact / "generated_kernels.py").is_file()
    return artifact


@pytest.mark.parametrize("scope", ("node", "module"))
def test_decode_matmul_preserves_persistent_program_without_explicit_mesh(tmp_path, scope):
    from flagmega.ir.schemas.execution_mesh import node_execution_mesh

    source, _ = _attention(ir.DType.BFLOAT16)
    projection = source.node_map["projection"]
    source = replace(
        source, nodes=tuple(source.node_map[name] for name in (*projection.inputs, projection.id)),
        functions=(replace(source.functions[0], parameters=projection.inputs, outputs=(projection.id,)),),
    )
    policy = {"kernel_program_kind": "persistent"}
    if scope == "node":
        source = replace(source, nodes=tuple(
            replace(node, metadata={**node.metadata, **policy}) if node.id == "projection" else node
            for node in source.nodes
        ))
    else:
        source = replace(source, metadata={**source.metadata, **policy})
    proposed = _propose_vectorization(source, tmp_path)
    module = ir.load_module(proposed)
    projection = module.node_map["projection"]
    assert node_execution_mesh(projection) is None
    assert projection.metadata.get("kernel_program_kind", module.metadata.get("kernel_program_kind")) == "persistent"
    artifact = _resume(proposed, tmp_path)
    final = ir.load_module(artifact / "ir" / "final.py")
    assert final.node_map["projection"].metadata.get("kernel_program_kind", final.metadata.get("kernel_program_kind")) == "persistent"


def _qkv(dtype, rows, *, biases, output_dtype, decode=False):
    class QKV(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type(dtype, (rows, 128)), id="value")
            widths = (256, 128, 128)
            weights = [self.input(f"{role}_weight", ir.tensor_type(dtype, (128, width)), id=f"{role}_weight")
                       for role, width in zip("qkv", widths, strict=True)]
            none = ir.F.builtin.none()
            bias_inputs = [self.input(f"{role}_bias", ir.tensor_type(dtype, (width,)), id=f"{role}_bias")
                           for role, width in zip("qkv", widths, strict=True)] if biases else []
            qkv = ir.F.nn.qkv_parallel_linear(
                value, *weights, *(bias_inputs or [none] * 3), *([none] * 6),
                num_heads=4, num_kv_heads=2, output_data_type=output_dtype, name="qkv",
            )
            self.function("main", (value, *weights, *bias_inputs), ir.F.tensors.get_items(qkv, 0, 1, 2))

    return QKV(dialect="high_level", stage="imported", entry="main", metadata=DECODE if decode else {}).build()


def _qkv_inputs(module, dtype, rows, device):
    import torch

    generator = torch.Generator(device=device).manual_seed(781)
    params = module.function_map[module.entry].parameters
    return {
        name: (torch.randint(-17, 18, (rows, 128) if name == "value" else tuple(
            dim.fixed_value for dim in module.node_map[name].type.shape
        ), device=device, generator=generator).to(getattr(torch, dtype.value)) / 32)
        for name in params
    }


def _run_artifact(artifact, bindings, expected):
    import torch

    from flagmega.runtime import GeneratedTirCallGraphModule, load

    actual = tuple(torch.empty_like(value) for value in expected)
    results = iter(actual)
    with load(artifact, device="cuda:0") as runtime:
        args = tuple(next(results) if spec["role"] == "result" else bindings[spec["buffer"] if spec["buffer"] in bindings else spec["value"]]
                     for spec in runtime.external_arguments)
        GeneratedTirCallGraphModule.prepare(runtime, *args)
        GeneratedTirCallGraphModule.run_into(runtime, *args)
    return actual


def _require_sm90():
    from tests.devices import is_nvidia_sm90

    if not is_nvidia_sm90(0):
        pytest.skip("cuda:0 requires NVIDIA SM90")
