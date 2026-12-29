# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ template section registrations for MoE operators."""

from __future__ import annotations

from flagmega.compiler.core.codegen.cpp.template_data.sections import register_cpp_template_sections

register_cpp_template_sections(
    "kernels/moe/quantized_moe_decode/gemv",
    """
        quantized_moe_decode_cpu_worker_gemv kernels/moe/quantized_moe_decode/platforms/cpu_worker/gemv
        routed_bank_down_amd_q4_wmma kernels/moe/routed_bank_down/platforms/amd/q4_wmma
        staged_routing_amd_group_routes kernels/moe/staged_routing/platforms/amd/group_routes
    """,
)
register_cpp_template_sections(
    "kernels/moe/routed_experts/platforms/hexagon/hvx",
    """
        dsa_paged_attention_amd_prefill_rows kernels/attention/dsa_paged_attention/platforms/amd/prefill_rows
        rms_norm_rope_amd_query_norm_rope kernels/attention/rms_norm_rope/platforms/amd/query_norm_rope
        routed_bank_down_amd_amd_dp4a_q4_0x8 kernels/moe/routed_bank_down/platforms/amd/amd_dp4a_q4_0x8
    """,
)
register_cpp_template_sections(
    "kernels/moe/staged_routing/portable",
    """
        routed_bank_gate_up_amd_q4_wmma kernels/moe/routed_bank_gate_up/platforms/amd/q4_wmma
        staged_routing_amd_local kernels/moe/staged_routing/platforms/amd/portable
    """,
)
