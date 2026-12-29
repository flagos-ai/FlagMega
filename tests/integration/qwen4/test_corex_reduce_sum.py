# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify CoreX ordinary staged_routing and reduce_sum tiles."""

from flagmega.compiler.core.codegen.triton.layout.single_owner import COREX_OWNER
from flagmega.compiler.core.codegen.triton.families.bindings.elementwise.reduce_sum import corex_hc_recipe
from flagmega.ir import DType, DimVar, DistributedType, Placement, SBP, TaskLaunchRecipe, VectorType, tensor_type


def _corex_tensor(dtype, shape, *, placement=COREX_OWNER, policies=None):
    tensor = tensor_type(dtype, shape)
    if policies is None:
        policies = (SBP.broadcast(),) * tensor.rank
    return DistributedType(tensor, policies, placement)


def test_corex_reduce_sum_recipe_contract():
    tokens = DimVar("tokens", 2, 2048)

    # Site A: 80 HC stream reductions (BF16 or FP32 input, row_tile=128).
    for src_dtype in (DType.BFLOAT16, DType.FLOAT32):
        for dst_dtype in (DType.FLOAT32, DType.BFLOAT16):
            prefill_src = _corex_tensor(src_dtype, (tokens, 4, 2048))
            prefill_dst = _corex_tensor(dst_dtype, (tokens, 2048))
            assert corex_hc_recipe(prefill_src, prefill_dst, {"axes": (1,), "keep_dims": False}) == TaskLaunchRecipe(
                tokens * 2048, 128, "ordinary",
            )
            decode_src = _corex_tensor(src_dtype, (1, 4, 2048))
            decode_dst = _corex_tensor(dst_dtype, (1, 2048))
            assert corex_hc_recipe(decode_src, decode_dst, {"axes": (1,), "keep_dims": False}) == TaskLaunchRecipe(
                2048, 128, "ordinary",
            )

    # Site B: 40 shared_expert_gate dot reductions (prefill tiled, decode untiled).
    gate_src = _corex_tensor(DType.FLOAT32, (tokens, 2048))
    gate_dst = _corex_tensor(DType.FLOAT32, (tokens, 1))
    assert corex_hc_recipe(gate_src, gate_dst, {"axes": (-1,), "keep_dims": True}) == TaskLaunchRecipe(
        tokens, 1, "ordinary",
    )
    assert corex_hc_recipe(
        _corex_tensor(DType.FLOAT32, (1, 2048)),
        _corex_tensor(DType.FLOAT32, (1, 1)),
        {"axes": (-1,), "keep_dims": True},
    ) is None

    # Site C: PLE key*query dot reductions (prefill and decode tiled with row_tile=1).
    for src_dtype in (DType.BFLOAT16, DType.FLOAT32):
        ple_src = _corex_tensor(src_dtype, (tokens, 4, 2048))
        ple_dst = _corex_tensor(DType.FLOAT32, (tokens, 4))
        assert corex_hc_recipe(ple_src, ple_dst, {"axes": (-1,), "keep_dims": False}) == TaskLaunchRecipe(
            tokens * 4, 1, "ordinary",
        )
        assert corex_hc_recipe(
            _corex_tensor(src_dtype, (1, 4, 2048)),
            _corex_tensor(DType.FLOAT32, (1, 4)),
            {"axes": (2,), "keep_dims": False},
        ) == TaskLaunchRecipe(4, 1, "ordinary")

    # Negative cases: short reduction axis, token-axis reduction, empty axes, vector output, non-CoreX placement.
    assert corex_hc_recipe(
        _corex_tensor(DType.FLOAT32, (tokens, 4)),
        _corex_tensor(DType.FLOAT32, (tokens, 1)),
        {"axes": (-1,), "keep_dims": True},
    ) is None
    assert corex_hc_recipe(
        _corex_tensor(DType.FLOAT32, (tokens, 2048)),
        _corex_tensor(DType.FLOAT32, (1, 2048)),
        {"axes": (0,), "keep_dims": True},
    ) is None
    assert corex_hc_recipe(gate_src, gate_src, {"axes": (), "keep_dims": True}) is None
    assert corex_hc_recipe(
        _corex_tensor(VectorType(DType.FLOAT32, (4,)), (tokens, 512)),
        _corex_tensor(VectorType(DType.FLOAT32, (4,)), (tokens, 1)),
        {"axes": (1,), "keep_dims": True},
    ) is None
    assert corex_hc_recipe(
        _corex_tensor(DType.FLOAT32, (tokens, 2048), placement=Placement((2,), "x", "b")),
        _corex_tensor(DType.FLOAT32, (tokens, 1), placement=Placement((2,), "x", "b")),
        {"axes": (1,), "keep_dims": True},
    ) is None
