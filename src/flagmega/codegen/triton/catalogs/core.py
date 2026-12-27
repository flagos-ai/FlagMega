# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Assemble the portable Triton catalog and its default preferences."""

from dataclasses import replace

from flagmega.codegen.triton.catalogs.matmul.dense_descriptor import dense_descriptor_implementations
from flagmega.codegen.triton.catalogs.matmul.dense_lhs_staging import dense_lhs_staging_implementations
from flagmega.codegen.triton.catalogs.matmul.dense_logical import dense_logical_implementations
from flagmega.codegen.triton.catalogs.matmul.dense_packed import dense_packed_implementations
from flagmega.codegen.triton.catalogs.portable import (
    portable_attention_implementations,
    portable_attention_preferences,
    portable_axis_reduction_implementations,
    portable_gather_implementations,
    portable_router_elementwise_implementations,
    portable_tensor_transform_implementations,
)
from flagmega.codegen.triton.catalogs.recurrent.tile import tile_implementations as recurrent_tile_implementations
from flagmega.codegen.triton.catalogs.sampling.tile import tile_implementations as sampling_tile_implementations
from flagmega.codegen.triton.catalogs.specification import (
    PLATFORM_TEMPLATED_FP8_MMA,
    without_untemplated_fp8_mma,
)
from flagmega.codegen.triton.families.distributed import tile_implementations as distributed_tile_implementations
from flagmega.codegen.triton.families.elementwise import tile_implementations as elementwise_tile_implementations
from flagmega.codegen.triton.families.embedding import tile_implementations as embedding_tile_implementations
from flagmega.codegen.triton.families.moe import tile_implementations as moe_tile_implementations
from flagmega.codegen.triton.families.norm import tile_implementations as norm_tile_implementations
from flagmega.codegen.triton.families.quantized_matmul import implementation as quantized_matmul
from flagmega.codegen.triton.implementation import (
    TritonImplementation as TritonImplementation,
)
from flagmega.codegen.triton.implementation import (
    TritonImplementationModel,
)


def portable_triton_implementation_model() -> TritonImplementationModel:
    """Describe implemented SM90 variants without putting machine knobs in rules."""

    _ragged_fusion = {
        "conv2d": ("conv_epilogue",),
        "swiglu": ("swiglu",),
        "norm_rope": ("norm_rope",),
        "gated_residual_add": ("gated_residual_add",),
        "gated_residual_norm": ("gated_residual_norm",),
    }
    ragged = tuple(
        TritonImplementation(
            f"tir.{family}.portable", family, "portable",
            contract=({"fusion_kinds": _ragged_fusion[family]} if family in _ragged_fusion else {}),
            facts={"required_codegen_backend": "triton"},
        )
        for family in ("rotary_positions", "ragged_kv_update", "ragged_paged_attention", "sdpa", "sparse_index_select",
                       "paged_sparse_index_select",
                       "ragged_gdn_convolution", "gated_delta_net", "depthwise_state_convolution", "gather_rows",
                       "symbolic_matmul", "conv2d", "swiglu", "norm_rope", "gated_residual_add", "gated_residual_norm")
    )
    implementations = (
        *ragged,
        *portable_tensor_transform_implementations(),
        *portable_gather_implementations(),
        *portable_axis_reduction_implementations(),
        *portable_router_elementwise_implementations(),
        *portable_attention_implementations(),
        *elementwise_tile_implementations(),
        *embedding_tile_implementations(),
        *moe_tile_implementations(),
        quantized_matmul(),
        *sampling_tile_implementations(),
        *norm_tile_implementations(),
        *recurrent_tile_implementations(),
        *distributed_tile_implementations(),
        *dense_logical_implementations(),
        *dense_packed_implementations(),
        *dense_descriptor_implementations(),
        )
    # Typed pointwise lanes use the existing portable elementwise templates.
    # Keep their semantic contract separate from scalar tensors and tensor-axis
    # packing. Scalar-only semantic operations retain their existing schema;
    # typed exponential/sigmoid use the explicit VectorizedUnary operation.
    identities = {implementation.id for implementation in implementations}
    implementations += tuple(
        replace(implementation,
                id=implementation.id.removesuffix(".scalar") + ".typed",
                parameters={**{key: value for key, value in implementation.parameters.items()
                               if key != "elements_per_program"}, "vector_groups": 32},
                contract={**implementation.contract, "vectorization_kind": "typed_elements"})
        for implementation in implementations
        if implementation.family == "elementwise" and implementation.contract.get("vectorization_kind") == "scalar"
        and implementation.contract.get("semantic_op") != "math.div"
        and implementation.id.removesuffix(".scalar") + ".typed" not in identities
    )
    implementations += dense_lhs_staging_implementations(next(
        value for value in implementations if value.id == "tir.dense_matmul.packed_tensor_descriptor_smem_pipeline_gemv"
    ))
    explicit_variants = {
        "tir.dense_matmul.tensor_descriptor_gemv",
        "tir.dense_matmul.tensor_descriptor_smem_pipeline_aux_gemv",
        "tir.dense_matmul.tensor_descriptor_smem_pipeline_gemv",
        "tir.dense_matmul.split_k_n_packed_tensor_descriptor_table_smem_pipeline_gemv",
    }
    implementations = tuple(
        replace(impl, facts={**impl.facts, "explicit_only": True})
        if (impl.id in explicit_variants or "lhs8192" in impl.id
            or (impl.family == "qkv_parallel_linear" and ("_n_tiled" in impl.id or "_direct_" in impl.id)))
        else impl for impl in implementations
    )
    preferences = {
        "l2_normalization": ("tir.l2_normalization.portable",),
        **portable_attention_preferences(),
        "greedy_sample": ("tir.greedy_sample.distributed_argmax",),
        "rms_norm": ("tir.rms_norm.portable",),
        "gdn_convolution": ("tir.gdn_convolution.persistent",),
        "distributed_boxing": (
            "tir.distributed_boxing.tensor_load",
            "tir.distributed_boxing.tensor_store",
            "tir.distributed_boxing.gather_reduce_scatter",
        ),
        "dense_matmul": (
            "tir.dense_matmul."
            "split_k_n_packed_tensor_descriptor_smem_pipeline_gemv",
            "tir.dense_matmul.split_k_n_packed_k_major_gemv_tn64",
            "tir.dense_matmul.split_k_n_packed_k_major_gemv_tn128",
            "tir.dense_matmul.split_k_n_packed_k_major_gemv_tn64_bk128",
            "tir.dense_matmul."
            "split_k_n_packed_tensor_descriptor_table_smem_pipeline_gemv",
            "tir.dense_matmul.split_k_n_packed_k_major_gemv",
            "tir.dense_matmul.split_k_packed_k_major_gemv",
            "tir.dense_matmul.split_k_gemv",
            "tir.dense_matmul.packed_tensor_descriptor_smem_pipeline_gemv",
            "tir.dense_matmul.packed_tensor_descriptor_table_smem_pipeline_gemv_tn64_bk512",
            "tir.dense_matmul.packed_k_major_gemv_tn64_bk256",
            "tir.dense_matmul.packed_k_major_gemv_tn128_bk128",
            "tir.dense_matmul.packed_k_major_gemv_tn128_bk256",
            "tir.dense_matmul.packed_k_major_gemv_tn32_bk128",
            "tir.dense_matmul.packed_k_major_gemv_tn16_bk128",
            "tir.dense_matmul.packed_k_major_gemv",
            "tir.dense_matmul.gemv",
            "tir.dense_matmul.tensor_descriptor_gemv",
            "tir.dense_matmul.tensor_descriptor_smem_pipeline_gemv",
            "tir.dense_matmul.tensor_descriptor_smem_pipeline_aux_gemv",
            "tir.dense_matmul.mma",
            "tir.dense_matmul.mma_scalar",
            "tir.dense_matmul.scalar_gemv",
        ),
    }
    # These templates emit the declared BF16 projection rounding before a
    # register-only F32 widening PostOps body. Other variants remain ineligible
    # for that contract until their own epilogue emitter supports it.
    implementations = tuple(
        replace(implementation, contract={**implementation.contract, "supports_projection_widening_post_ops": True})
        if implementation.family == "dense_matmul" and implementation.variant in {
            "packed_k_major_gemv", "packed_tensor_descriptor_smem_pipeline_gemv"}
        else implementation for implementation in implementations
    )
    return TritonImplementationModel(implementations, preferences, "nvidia-sm90/v46")


__all__ = [
    "PLATFORM_TEMPLATED_FP8_MMA",
    "portable_triton_implementation_model",
    "without_untemplated_fp8_mma",
]
