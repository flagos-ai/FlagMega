# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ template aliases, sections, and int8-weight bindings for matmul operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.cpp.bindings import register_cpp_int8_weight_kernel
from flagmega.compiler.core.codegen.cpp.template_data.sections import register_cpp_template_sections
from flagmega.compiler.core.codegen.cpp.template_index import (
    register_cpp_header_call,
    register_cpp_template_variants,
)
from flagmega.errors import CodegenError

register_cpp_header_call(
    "matmul/quantized_matmul",
    "cpu_native",
    headers=("ftt/quantized_ops.h", "ftt/ops/matmul/quantized_matmul_native.h"),
    body_lines=(
        "    if (ftt::arch::block_id() != 0) return;",
        "{{ entry.thread_identity() }}",
        "    ftt::ops::quantized_matmul_rows<{{ entry.native_encoding(call.encoding) }},",
        '        {{ "true" if call.uses_prequantized_block_dot else "false" }}>(',
        "        {{ call.tokens }}, {{ call.width }}, {{ call.k }},",
        "        [&](ftt::dim_t token) { (void)token; return {{ call.source | cppexpr }}; },",
        "        [&](ftt::dim_t token, ftt::dim_t column) {",
        "            (void)token; (void)column; return {{ call.weight | cppexpr }};",
        "        },",
        "        [&](ftt::dim_t token, ftt::dim_t column) {",
        "            (void)token; (void)column; return {{ call.output | cppexpr }};",
        "        },",
        "{% if call.uses_prequantized_block_dot %}",
        "        [&](const auto *input_row, const unsigned char *weight_row, ftt::dim_t k_len) {",
        '            return {{ entry.native_dot('
        'call.encoding, call.quantized_dot_op, "input_row", "weight_row", "k_len") }};',
        "        },",
        "{% else %}",
        "        [](const auto *, const unsigned char *, ftt::dim_t) { return 0.0f; },",
        "{% endif %}",
        "        [&](ftt::dim_t width, auto &&body) {",
        "            (void)width;",
        '{{ entry.strided_loop("column", call.width) }} {',
        "                body(column);",
        "            }",
        "        });",
    ),
)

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

register_cpp_template_sections(
    "kernels/quantized/block_fp8/platforms/hexagon/simt",
    """
        block_fp8_amd_simt kernels/quantized/block_fp8/platforms/amd/simt
    """,
)
register_cpp_template_sections(
    "kernels/quantized/block_fp8/simt",
    """
        block_fp8_amd_project_quantized_rows kernels/quantized/block_fp8/platforms/amd/_project_quantized_rows
        block_fp8_cpu_worker_simt kernels/quantized/block_fp8/platforms/cpu_worker/simt
    """,
)
register_cpp_template_sections(
    "kernels/quantized/matmul_glu/platforms/hexagon/simt",
    """
        qkv_rope_with_cache_hexagon_update_cache kernels/attention/qkv_rope_with_cache/platforms/hexagon/_update_cache
        rotary_embedding shared/attention/rotary_embedding
        rotary_embedding_hexagon shared/attention/platforms/hexagon/rotary_embedding
    """,
)
register_cpp_template_sections(
    "kernels/quantized/matmul_glu/simt",
    """
        block_fp8_amd_q4_wmma kernels/quantized/block_fp8/platforms/amd/q4_wmma
        block_fp8_amd_quantized_activation kernels/quantized/block_fp8/platforms/amd/_quantized_activation
        matmul_glu_cpu_worker_simt kernels/quantized/matmul_glu/platforms/cpu_worker/simt
    """,
)
