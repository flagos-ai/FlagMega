# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ template aliases, sections, and int8-weight bindings for matmul operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.cpp.bindings import register_cpp_int8_weight_kernel
from flagmega.compiler.core.codegen.cpp.template_data.sections import register_cpp_template_sections
from flagmega.compiler.core.codegen.cpp.template_index import register_cpp_template_variants
from flagmega.errors import CodegenError

register_cpp_template_variants(
    "matmul/dense_matmul",
    "shared/matmul/dense_matmul.cpp.jinja",
    "gemv packed_k_major_gemv split_k_n_packed_k_major_gemv split_k_packed_k_major_gemv",
    variant_option="dense_matmul_variant",
)
register_cpp_template_variants(
    "matmul/dense_matmul/platforms/cpu_worker",
    "shared/matmul/dense_matmul.cpp.jinja",
    "gemv",
    variant_option="dense_matmul_variant",
    options=(("dense_worker", "true"),),
)

register_cpp_template_sections(
    "shared/matmul/dense_glu_payload",
    """
        dense_matmul_glu_accumulate_gated_rows kernels/matmul/dense_matmul_glu/_accumulate_gated_rows
    """,
)
register_cpp_template_sections(
    "shared/matmul/dense_gemv_payload",
    """
        dense_matmul_warp_rows kernels/matmul/dense_matmul/platforms/amd/gemv
        dense_matmul_scalar_payload kernels/matmul/dense_matmul/_scalar_payload
    """,
    header_suffixes={"dense_matmul_warp_rows": " platform=amd"},
)
register_cpp_template_sections(
    "kernels/matmul/dense_matmul/platforms/cpu_worker/packed_k_major_gemv",
    """
        dense_matmul_finish_packed_rows kernels/matmul/dense_matmul/_finish_packed_rows
    """,
)
register_cpp_template_sections(
    "kernels/matmul/dense_matmul/platforms/hexagon/gemv",
    """
        dense_matmul_espressif_esp32p4_gemv kernels/matmul/dense_matmul/platforms/espressif/esp32p4/gemv
        sme_batches kernels/_shared/_sme_batches
    """,
)
register_cpp_template_sections(
    "kernels/matmul/interleaved_projection/platforms/hexagon/simt",
    """
        dense_matmul_glu_packed shared/matmul/dense_matmul_glu_packed
        interleaved_projection_simt kernels/matmul/interleaved_projection/simt
    """,
)


def _validate_qkv_int8_call(call, module) -> None:
    group_stride = int(call["weight_n_group_stride"])
    if group_stride % 128:
        raise CodegenError(
            "int8 fused QKV weights require 128-scalar n-groups.",
            stage=module.stage,
        )
    call["weight_scale_group_rows"] = group_stride // 128 * int(call["n_lane"])


register_cpp_int8_weight_kernel(
    "dense_matmul",
    ("packed_k_major_gemv", "packed_k_major_gemv_norm_stats"),
    (("weight_int8_scale_byte_offset", ("rhs",)),),
)
register_cpp_int8_weight_kernel(
    "dense_matmul_glu",
    ("packed_k_major_gemv",),
    (
        ("gate_int8_scale_byte_offset", ("gate_weight",)),
        ("up_int8_scale_byte_offset", ("up_weight",)),
    ),
)
register_cpp_int8_weight_kernel(
    "qkv_parallel_linear",
    ("packed_fused_gemv",),
    (("weight_int8_scale_byte_offset", ("weight", "q_weight_qkv_fused")),),
    validator=_validate_qkv_int8_call,
)
