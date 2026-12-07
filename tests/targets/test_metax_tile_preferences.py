# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for explicit opt-in MetaX C550 tile preferences."""
from __future__ import annotations

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.codegen.triton.renderer import render_triton_package
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.compiler import Compiler
from flagmega.errors import IRVerificationError
from flagmega.ir.ops.core import construction_scope
from flagmega.targets import MetaxC550Target, NvidiaSm90Target
from flagmega.targets.metax.options import (
    MetaxC550TilePreferences,
    apply_metax_c550_tile_preferences,
)
from flagmega.targets.portable_triton_implementations import (
    portable_triton_implementation_model,
)


def _build_small_linear_imported(*, k: int = 256, n: int = 256):
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    t_x = fm.tensor_type("bfloat16", (1, k))
    t_w = fm.tensor_type("bfloat16", (n, k))
    t_y = fm.tensor_type("bfloat16", (1, n))
    x = builder.var("x", t_x, id="x")
    w = builder.weight("w", t_w, source="memory", key="w", id="w")
    y = builder.call(
        "math.matmul",
        (x, w),
        t_y,
        id="proj",
        attrs={"transpose_a": False, "transpose_b": True},
    )
    builder.function("main", (x,), (y,))
    return replace(
        builder.build(entry="main"),
        metadata={"floating_point_contract": "strict"},
    )


def test_default_off_and_cuda_sm90_unchanged():
    stock = MetaxC550Target()
    assert stock.machine.tile_preferences is None
    assert stock.triton_implementation_model.name == "metax-c550-ordinary-pointer/v1"
    assert "tir.dense_matmul.packed_k_major_gemv_tn64_bk64" not in {
        i.id for i in stock.triton_implementation_model.implementations
    }
    # QKV tn256 (compute_num_warps=16) remains excluded by the 4-wave cap.
    assert "tir.qkv_parallel_linear.packed_fused_gemv_tn256" not in {
        i.id for i in stock.triton_implementation_model.implementations
    }
    # CUDA SM90 target is unaffected.
    sm90 = NvidiaSm90Target()
    assert "metax" not in sm90.triton_implementation_model.name


def test_tile_preferences_distinct_ids_and_preserved_across_target_copies():
    prefs = MetaxC550TilePreferences(dense_packed_gemv_block_k=64, glu_packed_gemv_tile_n=64)
    target = MetaxC550Target(tile_preferences=prefs)
    model = target.triton_implementation_model
    assert model.name == "metax-c550-ordinary-pointer/v1+dense_bk64+glu_tn64"

    by_id = {i.id: i for i in model.implementations}
    # Stock IDs remain untouched with their original parameters.
    assert by_id["tir.dense_matmul.packed_k_major_gemv_tn64_bk256"].parameters["block_k"] == 256
    assert by_id["tir.dense_matmul_glu.packed_k_major_gemv_tn16"].parameters["tile_n"] == 16
    # Derived IDs carry the exact opted-in parameters and lead family preferences.
    assert by_id["tir.dense_matmul.packed_k_major_gemv_tn64_bk64"].parameters["block_k"] == 64
    assert by_id["tir.dense_matmul.packed_k_major_gemv_tn64_bk64"].parameters["tile_n"] == 64
    assert by_id["tir.dense_matmul_glu.packed_k_major_gemv_tn64_bk128"].parameters["tile_n"] == 64
    assert model.preferences["dense_matmul"][0] == "tir.dense_matmul.packed_k_major_gemv_tn64_bk64"
    assert model.preferences["dense_matmul_glu"][0] == "tir.dense_matmul_glu.packed_k_major_gemv_tn64_bk128"
    # 4-wave cap is never relaxed for QKV tn256.
    assert "tir.qkv_parallel_linear.packed_fused_gemv_tn256" not in by_id

    # Both public recipe modes preserve the same catalog through placement.
    from flagmega.targets.metax import MetaxC550Options

    for mode in ('graph', 'prebound'):
        recipe = MetaxC550Options(mode=mode)
        configured = MetaxC550Target().with_target_options(recipe).with_placement(fm.Placement((2, 4), "yx", "bb"))
        assert configured.recipe == recipe
        assert configured.machine.tile_preferences == prefs
        assert configured.triton_implementation_model.snapshot() == model.snapshot()


def test_unreviewed_modified_stock_impl_still_rejected():
    base = portable_triton_implementation_model()
    mutated = replace(
        base,
        implementations=tuple(
            replace(i, parameters={**i.parameters, "block_k": 64})
            if i.id == "tir.dense_matmul.packed_k_major_gemv_tn64_bk256"
            else i
            for i in base.implementations
        ),
    )
    prefs = MetaxC550TilePreferences(dense_packed_gemv_block_k=64)
    with pytest.raises(IRVerificationError, match="Unreviewed C550 implementation"):
        MetaxC550Target(triton_implementation_model=mutated, tile_preferences=prefs)


def test_invalid_preference_values_rejected():
    with pytest.raises(ValueError, match="Unsupported dense_packed_gemv_block_k"):
        MetaxC550TilePreferences(dense_packed_gemv_block_k=128)
    with pytest.raises(ValueError, match="Unsupported glu_packed_gemv_tile_n"):
        MetaxC550TilePreferences(glu_packed_gemv_tile_n=32)
    with pytest.raises(ValueError, match="Unsupported dense_packed_gemv_block_k"):
        MetaxC550TilePreferences(dense_packed_gemv_block_k=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="MetaxC550TilePreferences"):
        MetaxC550Target(tile_preferences={"dense_packed_gemv_block_k": 64})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="MetaxC550TilePreferences"):
        apply_metax_c550_tile_preferences(
            MetaxC550Target().triton_implementation_model,
            {"dense_packed_gemv_block_k": 64},  # type: ignore[arg-type]
        )


def test_real_compiler_off_vs_on_emits_effective_block_k_in_source(tmp_path):
    imported = _build_small_linear_imported(k=256, n=256)
    placement = fm.Placement((2, 4), "yx", "bb")

    comp_off = Compiler()
    comp_off.target = MetaxC550Target().with_placement(placement)
    mod_off = comp_off.compile(imported).module

    prefs = MetaxC550TilePreferences(dense_packed_gemv_block_k=64)
    comp_on = Compiler()
    comp_on.target = MetaxC550Target(tile_preferences=prefs).with_placement(placement)
    mod_on = comp_on.compile(imported).module

    desc_off = describe_tir_package(mod_off, specialize_readonly_layout=True)
    desc_on = describe_tir_package(mod_on, specialize_readonly_layout=True)
    call_off = next(c for c in desc_off["render_calls"] if c["family"] == "dense_matmul")
    call_on = next(c for c in desc_on["render_calls"] if c["family"] == "dense_matmul")

    assert call_off["implementation"] == "tir.dense_matmul.packed_k_major_gemv_tn64_bk256"
    assert call_off["block_k"] == 256
    assert call_on["implementation"] == "tir.dense_matmul.packed_k_major_gemv_tn64_bk64"
    assert call_on["block_k"] == 64

    # Verify rendered Triton program source actually changes the K-loop step from 256 to 64.
    pkg_off = render_triton_package(mod_off, tmp_path / "off")
    pkg_on = render_triton_package(mod_on, tmp_path / "on")
    src_off = "\n".join(
        (tmp_path / "off" / p["source"]).read_text() for p in pkg_off["program_sources"]
    )
    src_on = "\n".join(
        (tmp_path / "on" / p["source"]).read_text() for p in pkg_on["program_sources"]
    )
    assert "dense_local_k_offsets = dense_local_k_start + tl.arange(0, 256)" in src_off
    assert "dense_local_k_offsets = dense_local_k_start + tl.arange(0, 64)" in src_on
    assert "dense_local_k_offsets = dense_local_k_start + tl.arange(0, 256)" not in src_on
