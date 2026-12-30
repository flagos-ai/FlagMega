# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile explicit core operator graphs through the public artifact CLI."""

from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources
import ast
import json

import pytest

from flagmega import ir
from flagmega.cli import main
from flagmega.ir import F
from flagmega.ir.ops.core import construction_scope
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.ir.core.tests.test_quantized_type_and_fused_region import _fused_body


def _operator_graph(kind):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")

    def operand(name, shape, dtype="float32"):
        return builder.var(name, ir.tensor_type(dtype, shape), id=name)

    with construction_scope(builder):
        if kind == "moe":
            x = operand("x", (3, 17))
            logits = operand("logits", (3, 6))
            bank = operand("bank", (6, 20, 17))
            ids, weights = F.tensors.get_items(
                F.nn.moe_route(logits, topk=2, group_count=2, topk_group=1), 0, 1,
            )
            projected = F.nn.grouped_matmul(x, bank, ids)
            inputs, outputs = (x, logits, bank), (F.nn.moe_combine(projected, weights),)
        elif kind == "sparse":
            q = operand("query", (3, 2, 17))
            keys = operand("keys", (2, 11, 17))
            offsets = operand("offsets", (3,), "int32")
            inputs, outputs = (q, keys, offsets), (F.nn.sparse_index_select(q, keys, offsets, topk=3),)
        elif kind == "paged_sparse":
            tokens = ir.DimVar("tokens", 1, 8)
            config = PagedAttentionStateConfig(
                1, 2, 16, block_size=8, num_blocks=10, max_num_seqs=2, max_batched_tokens=8,
                max_blocks_per_seq=5, tokens=tokens,
            )
            q = operand("query", (tokens, 4, 16), "bfloat16")
            indices = operand("indices", (tokens, 3), "int32")
            state = builder.var("state", config.ref_type, id="state")
            layer = F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            inputs = (q, state, indices)
            outputs = (F.nn.paged_attention(
                q, state, layer, indices, scale=0.25, layout=("seq", "head", "dim"), hidden_size=64,
            ),)
        else:
            _, body = _fused_body()
            lhs, rhs = operand("lhs", (2, 4)), operand("rhs", (2, 4))
            inputs = (lhs, rhs)
            outputs = tuple(F.tensors.get_items(F.builtin.fused_region(*inputs, region=body), 0, 1))
    builder.function("main", inputs, outputs)
    return builder.build(entry="main")


@pytest.mark.parametrize(("kind", "expected"), [
    ("moe", {"nn.moe_route", "nn.grouped_matmul", "nn.moe_combine"}),
    ("sparse", {"nn.sparse_index_select"}),
    ("paged_sparse", {"nn.paged_attention"}),
    ("fused", {"math.vectorized_binary", "math.vectorized_unary"}),
])
def test_core_operator_artifacts(tmp_path, capsys, kind, expected):
    def invoke(*args):
        assert main([*map(str, args), "--json"]) == 0, capsys.readouterr().out
        return json.loads(capsys.readouterr().out)

    source = ir.emit_module(_operator_graph(kind), tmp_path / "imported.py")
    invoke("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    artifact = tmp_path / "artifact"
    invoke("compile", "--input", source, "--target", "nvidia-sm120",
           "--codegen-backend", "triton", "--emit-executable", "--output", artifact)
    final = artifact / "ir/final.py"
    invoke("verify", final, "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    assert invoke("artifact", "verify", artifact)["ok"]
    compiled = ir.load_module(final)
    assert expected <= {definition.dispatch.semantic_op for definition in compiled.kernel_definitions}
    ast.parse(read_program_sources(artifact))
