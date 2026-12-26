# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for CoreX BI-V150 decode HC_down TN=8/BK=256 selection."""

from __future__ import annotations

import ast
import re
from dataclasses import fields, replace

import pytest

from flagmega import ir as fm
from flagmega import targets
from flagmega.artifacts import verify_artifact, write_artifact
from flagmega.codegen.triton.families import matmul as dense_matmul_candidates
from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model
from flagmega.codegen.triton.implementation import implementation_catalog_for
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.tir.kernels.kernel_definition import replace_kernel_callables, replace_kernel_dispatch
from flagmega.ir.types.dim_expr import DimVar
from flagmega.targets import IluvatarBiV150Target
from flagmega.targets.iluvatar.machine import IluvatarTargetConfig
from tests.compiler_host import compiler_for_target

_TN8_ID = "tir.dense_matmul.packed_k_major_gemv_tn8_bk256"
_TN64_ID = "tir.dense_matmul.packed_k_major_gemv_tn64_bk256"


def _g32_metadata(**overrides):
    metadata = {
        "model_type": "qwen4_moe",
        "numerical_contract": "qwen4-gguf-w4a16-g32",
        "imported_layer_indices": tuple(range(40)),
    }
    metadata.update(overrides)
    return metadata


def _packed_projection_module(
    *,
    tokens=1,
    k=8192,
    n=264,
    output_dtype="bfloat16",
    metadata=None,
):
    builder = fm.IRBuilder(
        dialect="high_level",
        stage="imported",
        metadata=_g32_metadata() if metadata is None else metadata,
    )
    lhs_type = fm.tensor_type("bfloat16", (tokens, k))
    weight_type = fm.tensor_type("bfloat16", (n, k))
    result_type = fm.tensor_type(output_dtype, (tokens, n))
    value = builder.var("value", lhs_type, id="value")
    weight = builder.weight("weight", weight_type, source="memory", key="weight", id="weight")
    attrs = {"transpose_a": False, "transpose_b": True}
    if output_dtype != "bfloat16":
        attrs["output_data_type"] = output_dtype
    projection = builder.call(
        "math.matmul",
        (value, weight),
        result_type,
        id="projection",
        attrs=attrs,
    )
    builder.function("main", (value,), (projection,))
    return builder.build(entry="main")


def test_iluvatar_catalog_registers_tn8_bk256_without_mutating_portable_or_other_targets():
    model = IluvatarBiV150Target().triton_implementation_model
    tn8 = model.implementation(_TN8_ID)
    tn64 = model.implementation(_TN64_ID)
    assert tn8 is not None
    assert tn64 is not None
    assert (tn8.family, tn8.variant) == ("dense_matmul", "packed_k_major_gemv")
    assert dict(tn8.parameters) == {"block_k": 256, "tile_n": 8}
    assert dict(tn8.contract) == dict(tn64.contract)
    assert tn8.requires == ()
    assert dict(tn8.facts) == dict(tn64.facts)
    prefs = model.preferences["dense_matmul"]
    assert _TN64_ID in prefs
    assert _TN8_ID in prefs
    assert prefs.index(_TN64_ID) < prefs.index(_TN8_ID)

    portable = portable_triton_implementation_model()
    assert portable.implementation(_TN8_ID) is None
    assert _TN8_ID not in portable.preferences.get("dense_matmul", ())

    for target_name in ("nvidia-sm90", "nvidia-sm120", "amd-gfx1100", "amd-gfx1201", "ascend-910"):
        other_model = implementation_catalog_for(targets.get_target(target_name))
        assert other_model.implementation(_TN8_ID) is None

    assert tuple(field.name for field in fields(IluvatarTargetConfig)) == (
        "qkv_pipeline_stages",
        "qkv_block_n",
        "enable_qkv_pipeline",
    )
