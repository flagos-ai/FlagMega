# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Map logical C++ template names to selectors in the built-in emitters.

Logical names retain platform fallback and the template identities recorded in
package descriptors. A section can be a whole kernel or one part of a family.
"""

from __future__ import annotations


def _sections(template: str, routes: str) -> dict[str, tuple[str, str]]:
    return {
        path + ".cpp.jinja": (template + ".cpp.jinja", section)
        for section, path in (line.split() for line in routes.strip().splitlines())
    }


TEMPLATE_SECTIONS = {
    **_sections("shared/matmul/dense_glu_payload", """
        dense_matmul_glu_accumulate_gated_rows kernels/matmul/dense_matmul_glu/_accumulate_gated_rows
    """),
    **_sections("shared/matmul/dense_gemv_payload", """
        dense_matmul_amd_gemv kernels/matmul/dense_matmul/platforms/amd/gemv
        dense_matmul_scalar_payload kernels/matmul/dense_matmul/_scalar_payload
    """),
    **_sections("shared/attention/attention_epilogues", """
        bind_rotary_inputs_hexagon kernels/attention/qkv_rope_with_cache/platforms/hexagon/_bind_rotary_inputs
        gated_attention_amd kernels/attention/paged_attention_gated_combine/platforms/amd/gated_attention
    """),
    **_sections("shared/elementwise/row_reductions", """
        reduce_sum shared/elementwise/reduce_sum
    """),
    **_sections("shared/norm/norm_kernels", """
        norm_stats_cpu_worker_local kernels/norm/norm_stats/platforms/cpu_worker/local
        norm_stats shared/norm/norm_stats
    """),
    **_sections("shared/distributed/boxing_kernels", """
        distributed_boxing shared/distributed/distributed_boxing
    """),
    **_sections("entrypoints/accelerator_launch", """
        hexagon_launch entrypoints/platforms/hexagon/_launch
        nvidia_launch entrypoints/platforms/nvidia/_launch
        nvidia_profile_launch entrypoints/platforms/nvidia/_profile_launch
    """),
    **_sections("entrypoints/call_graph", """
        host_launch entrypoints/_host_launch
    """),
    **_sections("entrypoints/cpu_worker_call_graph", """
        cpu_diagnostics entrypoints/platforms/cpu/_diagnostics
        cpu_launch entrypoints/platforms/cpu/_launch
    """),
    **_sections("entrypoints/embedded_launch", """
        espressif_esp32p4_launch entrypoints/platforms/espressif/esp32p4/launch
        spacemit_k3_launch entrypoints/platforms/spacemit/k3/launch
    """),
    **_sections("kernels/attention/qsa_indexer/platforms/amd/_score_candidates", """
    """),
    **_sections("kernels/attention/rope/platforms/hexagon/decode", """
        qsa_indexer_amd_decode kernels/attention/qsa_indexer/platforms/amd/decode
        rope_decode kernels/attention/rope/decode
    """),
    **_sections("kernels/attention/update_paged_attention_kv_cache/platforms/hexagon/decode", """
        dsa_paged_attention_amd_decode kernels/attention/dsa_paged_attention/platforms/amd/decode
    """),
    **_sections("kernels/elementwise/reduce_sum/platforms/hexagon/local", """
        qkv_rope_with_cache_rotate_heads kernels/attention/qkv_rope_with_cache/_rotate_heads
        update_paged_attention_kv_cache shared/attention/update_paged_attention_kv_cache
    """),
    **_sections("kernels/embedding/embedding/platforms/cpu_worker/decode", """
        embedding_hexagon shared/embedding/platforms/hexagon/embedding
        routed_bank_gate_up_amd_amd_dp4a_q4_0x8 kernels/moe/routed_bank_gate_up/platforms/amd/amd_dp4a_q4_0x8
    """),
    **_sections("kernels/matmul/dense_matmul/platforms/cpu_worker/packed_k_major_gemv", """
        dense_matmul_finish_packed_rows kernels/matmul/dense_matmul/_finish_packed_rows
    """),
    **_sections("kernels/matmul/dense_matmul/platforms/hexagon/gemv", """
        dense_matmul_espressif_esp32p4_gemv kernels/matmul/dense_matmul/platforms/espressif/esp32p4/gemv
        sme_batches kernels/_shared/_sme_batches
    """),
    **_sections("kernels/matmul/interleaved_projection/platforms/hexagon/simt", """
        dense_matmul_glu_packed shared/matmul/dense_matmul_glu_packed
        interleaved_projection_simt kernels/matmul/interleaved_projection/simt
    """),
    **_sections("kernels/moe/quantized_moe_decode/gemv", """
        quantized_moe_decode_cpu_worker_gemv kernels/moe/quantized_moe_decode/platforms/cpu_worker/gemv
        routed_bank_down_amd_q4_wmma kernels/moe/routed_bank_down/platforms/amd/q4_wmma
        staged_routing_amd_group_routes kernels/moe/staged_routing/platforms/amd/group_routes
    """),
    **_sections("kernels/moe/routed_experts/platforms/hexagon/hvx", """
        dsa_paged_attention_amd_prefill_rows kernels/attention/dsa_paged_attention/platforms/amd/prefill_rows
        rms_norm_rope_amd_query_norm_rope kernels/attention/rms_norm_rope/platforms/amd/query_norm_rope
        routed_bank_down_amd_amd_dp4a_q4_0x8 kernels/moe/routed_bank_down/platforms/amd/amd_dp4a_q4_0x8
    """),
    **_sections("kernels/moe/staged_routing/local", """
        routed_bank_gate_up_amd_q4_wmma kernels/moe/routed_bank_gate_up/platforms/amd/q4_wmma
        staged_routing_amd_local kernels/moe/staged_routing/platforms/amd/local
    """),
    **_sections("kernels/quantized/block_fp8/platforms/hexagon/simt", """
        block_fp8_amd_simt kernels/quantized/block_fp8/platforms/amd/simt
    """),
    **_sections("kernels/quantized/block_fp8/simt", """
        block_fp8_amd_project_quantized_rows kernels/quantized/block_fp8/platforms/amd/_project_quantized_rows
        block_fp8_cpu_worker_simt kernels/quantized/block_fp8/platforms/cpu_worker/simt
    """),
    **_sections("kernels/quantized/matmul_glu/platforms/hexagon/simt", """
        qkv_rope_with_cache_hexagon_update_cache kernels/attention/qkv_rope_with_cache/platforms/hexagon/_update_cache
        rotary_embedding shared/attention/rotary_embedding
        rotary_embedding_hexagon shared/attention/platforms/hexagon/rotary_embedding
    """),
    **_sections("kernels/quantized/matmul_glu/simt", """
        block_fp8_amd_q4_wmma kernels/quantized/block_fp8/platforms/amd/q4_wmma
        block_fp8_amd_quantized_activation kernels/quantized/block_fp8/platforms/amd/_quantized_activation
        matmul_glu_cpu_worker_simt kernels/quantized/matmul_glu/platforms/cpu_worker/simt
    """),
    **_sections("kernels/recurrent/gdn_recurrent/platforms/hexagon/_recurrent_chunk", """
        gdn_convolution_amd_prefill_tiles kernels/recurrent/gdn_convolution/platforms/amd/prefill_tiles
    """),
    **_sections("kernels/recurrent/gdn_recurrent/platforms/hexagon/persistent", """
        gdn_recurrent_hexagon_recurrent_normalize kernels/recurrent/gdn_recurrent/platforms/hexagon/_recurrent_normalize
    """),
    **_sections("kernels/recurrent/ple_gated_norm/decode", """
        causal_conv1d shared/recurrent/causal_conv1d
        gdn_recurrent_cpu_worker_persistent kernels/recurrent/gdn_recurrent/platforms/cpu_worker/persistent
    """),
    **_sections("kernels/recurrent/ple_grouped_gate/decode", """
        gdn_recurrent_amd_persistent kernels/recurrent/gdn_recurrent/platforms/amd/persistent
        gdn_recurrent_persistent kernels/recurrent/gdn_recurrent/persistent
    """),
    **_sections("kernels/recurrent/ple_short_conv/decode", """
        gdn_recurrent_amd_sequence kernels/recurrent/gdn_recurrent/platforms/amd/sequence
        gdn_recurrent_hexagon_recurrent_decode kernels/recurrent/gdn_recurrent/platforms/hexagon/_recurrent_decode
    """),
    **_sections("kernels/residual/hc_gate_scale/local", """
        dense_matmul_accumulate_rows kernels/matmul/dense_matmul/_accumulate_rows
        dense_matmul_amd_split_wmma kernels/matmul/dense_matmul/platforms/amd/split_wmma
        dense_matmul_reduce_norm_stats kernels/matmul/dense_matmul/_reduce_norm_stats
    """),
    **_sections("kernels/residual/hc_pre_collapse/local", """
        dense_matmul_glu shared/matmul/dense_matmul_glu
        hc_pre_collapse_amd_q4_wmma kernels/residual/hc_pre_collapse/platforms/amd/q4_wmma
    """),
    **_sections("kernels/residual/hc_pre_down_gate/local", """
        norm_apply shared/norm/norm_apply
    """),
    **_sections("kernels/residual/hc_pre_norm/local", """
        dense_matmul shared/matmul/dense_matmul
        dense_matmul_cpu_packed_k_major_gemv kernels/matmul/dense_matmul/platforms/cpu/packed_k_major_gemv
        dense_matmul_packed_accumulation kernels/matmul/dense_matmul/_packed_accumulation
        hc_pre_norm_amd_inject_norm_rows kernels/residual/hc_pre_norm/platforms/amd/inject_norm_rows
    """),
    **_sections("kernels/residual/hyper_inject/local", """
        elementwise shared/elementwise/elementwise
        elementwise_espressif_esp32p4_elu kernels/elementwise/elementwise/platforms/espressif/esp32p4/elu
        elementwise_hexagon_apply_vectors kernels/elementwise/elementwise/platforms/hexagon/_apply_vectors
        hyper_inject_amd_gate_dot kernels/residual/hyper_inject/platforms/amd/gate_dot
        hyper_inject_amd_routed_rows kernels/residual/hyper_inject/platforms/amd/routed_rows
    """),
    **_sections("kernels/sampling/greedy_sample/distributed_argmax", """
        embedding shared/embedding/embedding
    """),
    **_sections("kernels/tensor/broadcast_to/platforms/hexagon/local", """
        broadcast_to_local kernels/tensor/broadcast_to/local
    """),
    **_sections("kernels/tensor/concat/local", """
        append_value_cache_hexagon kernels/attention/qkv_rope_with_cache/platforms/hexagon/_append_value_cache
        rotate_query_key_hexagon kernels/attention/qkv_rope_with_cache/platforms/hexagon/_rotate_query_key
        tensor_transform shared/tensor/tensor_transform
    """),
    **_sections("module", """
        program_launch entrypoints/program_launch
    """),
    **_sections("shared/attention/platforms/hexagon/qkv_rope_with_cache", """
        rotate_decode_rows_hexagon kernels/attention/qkv_rope_with_cache/platforms/hexagon/_rotate_decode_rows
    """),
}
