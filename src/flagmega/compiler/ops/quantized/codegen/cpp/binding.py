# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ template section registrations for quantized operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.cpp.template_data.sections import register_cpp_template_sections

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
