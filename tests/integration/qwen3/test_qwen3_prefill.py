# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Multi-token Qwen3 import, projection selection, and lowering on AMD and Enflame."""

import pytest

from flagmega.compiler.core.codegen.triton.tir_package import describe_tir_package
from flagmega.compiler import Compiler
from flagmega.errors import ImporterError
from flagmega.compiler.core.options import CompileOptions
from flagmega.compiler.core.importer import import_model
from flagmega.ir import DimVar
from flagmega.compiler.core.passes.core.shape_bucket import refine_shape_bucket

from tests.integration.qwen3.helpers import full_checkpoint, full_checkpoint_wmma

AMD_TARGETS = ("amd-gfx1100", "amd-gfx1201")
ENFLAME_TARGET = "enflame-gcu400"


def _tir_default(target_name, rows, *, placement=None):
    from flagmega import ir as fm

    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    value = builder.var("value", fm.tensor_type("bfloat16", (rows, 2048)), id="value")
    weight = builder.weight(
        "weight",
        fm.tensor_type("bfloat16", (2048, 2048)),
        source="memory",
        key="weight",
        id="weight",
    )
    projection = builder.call(
        "math.matmul",
        (value, weight),
        fm.tensor_type("bfloat16", (rows, 2048)),
        id="projection",
        attrs={"transpose_a": False, "transpose_b": True},
    )
    builder.function("main", (value, ), (projection, ))
    module = Compiler(CompileOptions(target=target_name, placement=placement)).compile(builder.build(entry="main"),
                                                                  stop_after="fuse-regions").module
    point = next(p for p in module.selection_points if p.id == "tir.projection")
    return point.default_candidate


def test_one_decoder_refines_token_and_logits_rows_independently():
    module = import_model(full_checkpoint(num_hidden_layers=2), buckets=[("decode", 1, 1), ("prefill", 2, 8)],
                          max_num_seqs=1)
    decode = refine_shape_bucket(module, bucket="decode")
    prefill = refine_shape_bucket(module, bucket="prefill")
    assert decode.node_map["input_ids"].type.shape[0].fixed_value == 1
    assert prefill.node_map["input_ids"].type.shape[0] == DimVar("tokens", 2, 8)
    assert prefill.node_map["select_logits_hidden"].inputs[-1] == "logits_indices"
    assert prefill.node_map["logits"].type.shape[0].fixed_value == 1
    assert prefill.node_map["lm_head"].type.shape[0].fixed_value == 1
    assert all(any(node.op == "nn.greedy_sample" for node in variant.nodes) for variant in (decode, prefill))


def test_invalid_token_capacity_is_rejected():
    with pytest.raises(ImporterError):
        import_model(full_checkpoint(num_hidden_layers=1), max_batched_tokens=0)


@pytest.mark.parametrize("target_name", AMD_TARGETS)
def test_m_gt_1_matmul_auto_selects_wmma(target_name):
    # A standalone M>1 (GEMM) bf16 matmul auto-selects the tensor-core (WMMA)
    # tir.dense_matmul.mma on a WMMA-capable target, while M==1 stays the packed
    # gemv. Prefill's lm_head is M=1 (last-token), so this WMMA path is what the
    # per-token layer GEMMs take, not the lm_head.
    assert _tir_default(target_name, 128) == "tir.dense_matmul.mma_scalar"
    assert _tir_default(target_name, 1) != "tir.dense_matmul.mma_scalar"


def test_enflame_m_gt_1_matmul_selects_gcu_gemm():
    # GCU400 exposes its SIMD GMM instruction through the logical mma path
    # when M>1; the M=1 decode case stays on the GEMV path instead of padding
    # a single row to the 32-row GEMM tile.
    from flagmega.ir import Placement

    placement = Placement((1,), "x", "b")
    assert _tir_default(ENFLAME_TARGET, 128, placement=placement) == "tir.dense_matmul.gcu_mma"
    assert _tir_default(ENFLAME_TARGET, 1, placement=placement) != "tir.dense_matmul.gcu_mma"


# The short prompt checks basic lowering. A ragged prompt on both targets
# gives the fused epilogue multiple rows per owner.
@pytest.mark.full_model
@pytest.mark.parametrize("target_name,num_tokens", [("amd-gfx1100", 3), ("amd-gfx1100", 33), ("amd-gfx1201", 33)])
def test_prefill_full_lowering_completes(target_name, num_tokens):
    # A multi-token prefill lowers through code generation end to end, including
    # the after-attention fused residual/RMS-norm. Before the batched
    # norm-statistics epilogue existed this raised an IRVerificationError
    # ("No reviewed Triton TIR candidate ... ftt.gather_reduce_add_norm_apply"):
    # the fused combine's provider only offered a single decode row.
    module = import_model(
        full_checkpoint_wmma(num_hidden_layers=2),
        buckets=[("prefill", num_tokens, num_tokens)], max_num_seqs=1,
    )
    compiled = Compiler(CompileOptions(target=target_name)).compile(module)
    assert describe_tir_package(compiled.module)


@pytest.mark.full_model
def test_prefill_token_sharded_rms_norm():
    module = import_model(
        full_checkpoint_wmma(num_hidden_layers=2),
        buckets=[("prefill", 17, 17)], max_num_seqs=1,
    )
    compiled = Compiler(CompileOptions(target="amd-gfx1201")).compile(module)
    assert describe_tir_package(compiled.module)


@pytest.mark.full_model
@pytest.mark.parametrize("num_tokens", [3, 17, 33])
def test_prefill_full_lowering_completes_on_enflame(num_tokens):
    module = import_model(
        full_checkpoint_wmma(num_hidden_layers=2),
        buckets=[("prefill", num_tokens, num_tokens)], max_num_seqs=1,
    )
    compiled = Compiler(CompileOptions(target=ENFLAME_TARGET)).compile(module)
    assert describe_tir_package(compiled.module)
    selected = {selection.candidate_id for selection in compiled.module.selections}
    assert "tir.dense_matmul.gcu_mma" in selected
