# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select reviewed ordinary native-address decode leaves, not model schedules."""
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.renderers.quantized.ggml_decode_renderer import leaf_parameters
from flagmega.codegen.triton.candidates.core import TritonCandidateProposal

FAMILIES = {
    'nn.ggml_prepare_activation': 'ggml_prepare_activation',
    'nn.ggml_matvec': 'ggml_matvec',
    'nn.ggml_routed_matvec': 'ggml_routed_matvec',
    'nn.ggml_matvec_batch': 'ggml_matvec_batch',
    'nn.ggml_routed_matvec_batch': 'ggml_routed_matvec_batch',
    'nn.ggml_grouped_matvec_batch': 'ggml_routed_matvec_batch',
    'nn.ggml_gather_rows': 'ggml_gather_rows',
    'nn.decode_router': 'decode_router',
    'nn.decode_hc_norm_batch': 'decode_hc_norm_batch',
    'nn.decode_gdn_normalize_batch': 'decode_gdn_normalize_batch',
    'nn.decode_qsa_qkv_rope_kv_batch': 'decode_qsa_qkv_rope_kv_batch',
    'nn.decode_qsa_pool_score_batch': 'decode_qsa_pool_score_batch',
    'nn.decode_qsa_cache_write_batch': 'decode_qsa_cache_write_batch',
    'nn.decode_shift_conv_norm_ring_batch': 'decode_shift_conv_norm_ring_batch',
    'nn.decode_qsa_all_visible_pools': 'decode_qsa_all_visible_pools',
    'nn.decode_qsa_pool_select_batch': 'decode_qsa_pool_select_batch',
    'nn.decode_qsa_sparse_attend_gate_batch': 'decode_qsa_sparse_attend_gate_batch',
    'nn.decode_hc_norm_prepare_batch': 'decode_hc_norm_prepare_batch',
    'nn.decode_hc_add_norm_prepare_batch': 'decode_hc_norm_prepare_batch',
    'nn.decode_hc_moe_norm_prepare_batch': 'decode_hc_moe_norm_prepare_batch',
    'nn.decode_hc_down_low_prepare_batch': 'decode_hc_down_low_prepare_batch',
    'nn.decode_hc_up_collapse_prepare_batch': 'decode_hc_up_collapse_prepare_batch',
    'nn.decode_hc_low_up_collapse_prepare_batch': 'decode_hc_low_up_collapse_prepare_batch',
    'nn.decode_hc_low_prepare_batch': 'decode_hc_low_prepare_batch',
    'nn.decode_hc_collapse_prepare_batch': 'decode_hc_collapse_prepare_batch',
    'nn.decode_gdn_gated_rms_prepare_batch': 'decode_gdn_gated_rms_prepare_batch',
    'nn.decode_swiglu_prepare_batch': 'decode_swiglu_prepare_batch',
    'nn.decode_hc_low_inject_batch': 'decode_hc_low_inject_batch',
    'nn.decode_hc_collapse_batch': 'decode_hc_collapse_batch',
    'nn.decode_hc_add_batch': 'decode_hc_add_batch',
    'nn.decode_router_batch': 'decode_router_batch',
    'nn.decode_router_gemv_topk_batch': 'decode_router_gemv_topk_batch',
    'nn.decode_moe_combine_batch': 'decode_moe_combine_batch',
    'nn.decode_shift_conv_ring_batch': 'decode_shift_conv_ring_batch',
    'nn.decode_delta_recurrence_ring_batch': 'decode_delta_recurrence_ring_batch',
    'nn.decode_gdn_gated_rms_batch': 'decode_gdn_gated_rms_batch',
    'nn.decode_ngram_hash': 'decode_ngram_hash',
    'nn.decode_history_advance': 'decode_history_advance',
    'nn.decode_history_position': 'decode_history_position',
    'nn.decode_shift_conv': 'decode_shift_conv',
    'nn.decode_dilated_conv': 'decode_dilated_conv',
    'nn.decode_delta_recurrence': 'decode_delta_recurrence',
    'nn.decode_shift_conv_ring': 'decode_shift_conv_ring',
    'nn.decode_delta_recurrence_ring': 'decode_delta_recurrence_ring',
    'nn.decode_dilated_conv_ring': 'decode_dilated_conv_ring',
    'nn.decode_speculative_commit': 'decode_speculative_commit',
    'nn.decode_speculative_feedback': 'decode_speculative_feedback',
    'nn.decode_speculative_seed': 'decode_speculative_seed',
    'nn.decode_ngram_hash_ring': 'decode_ngram_hash_ring',
    'nn.decode_history_advance_ring': 'decode_history_advance_ring',
    'nn.decode_control_read': 'decode_control_read',
    'nn.decode_pooled_index_write': 'decode_pooled_index_write',
    'nn.decode_pooled_index_score': 'decode_pooled_index_score',
    'nn.decode_pool_selection': 'decode_pool_selection',
    'nn.decode_paged_kv_write': 'decode_paged_kv_write',
    'nn.decode_sparse_paged_attention': 'decode_sparse_paged_attention',
    'nn.decode_position_rope': 'decode_position_rope',
    'nn.decode_grouped_rms': 'decode_grouped_rms',
    'nn.decode_ple_gate': 'decode_ple_gate',
    'nn.decode_gdn_normalize': 'decode_gdn_normalize',
    'nn.decode_route_weighted_sum': 'decode_route_weighted_sum',
}


def ordinary_implementations():
    return tuple(TritonImplementation('tir.' + family + '.ordinary', family, 'ordinary',
                                      {'compute_num_warps': 4}, facts={'portable_triton': True})
                 for family in dict.fromkeys(FAMILIES.values()))


class GGMLDecodeCandidateProvider:
    op_names = frozenset(FAMILIES)

    def propose(self, node, context):
        family = FAMILIES[node.op]
        inputs = [context.module.node_map[x].type for x in node.inputs]
        from flagmega.passes.packed_linear_tile import (
            POLICY, Q5K_HEADER_WORDS_POLICY, ROUTED_Q4K_HEADER_WORDS_POLICY,
            ROUTED_IQ4XS_HEADER_POLICY, Q8_SCALE_BLOCKS_POLICY, Q6_TAIL_SCALE_POLICY,
        )
        from flagmega.codegen.triton.renderers.quantized.ggml_decode_renderer import packed_row_panel_eligible
        enable = (context.module.metadata.get('packed_linear_tile_policy') == POLICY
                  and getattr(context.target, 'name', None) == 'metax-c550')
        panels = 2 if enable and packed_row_panel_eligible(node.op, node.attrs, inputs, node.type, node.effect.is_pure) else 1
        paired_gdn_heads = (context.module.metadata.get('codegen_backend') == 'triton-tle'
                 and getattr(context.target, 'name', None) == 'metax-c550')
        leaf, grid = leaf_parameters(node.op, node.attrs, inputs, node.type, row_panels=panels,
                                     c550_paired_gdn_heads=paired_gdn_heads)
        parameters = {'decode_leaf_grid': grid, **({'row_panels': panels} if panels > 1 else {})}
        if leaf.get('head_rows') or leaf.get('head_half_rows'):
            parameters['c550_paired_gdn_heads'] = True
        if panels == 1 and node.effect.is_pure and getattr(context.target, 'name', None) == 'metax-c550':
            metadata = context.module.metadata
            encoding = node.attrs.get('encoding')
            if family in ('ggml_matvec', 'ggml_matvec_batch') and encoding == 'Q5_K':
                if metadata.get('packed_header_policy') == Q5K_HEADER_WORDS_POLICY:
                    parameters['q5k_header_words'] = True
                    if metadata.get('packed_q5_nibble_pairs') is True and node.attrs['k'] % 256 == 0:
                        parameters['q5_nibble_pairs'] = True
            if (family in ('ggml_routed_matvec', 'ggml_routed_matvec_batch') and encoding == 'Q4_K'
                    and metadata.get('packed_routed_header_policy') == ROUTED_Q4K_HEADER_WORDS_POLICY):
                parameters['q4k_header_words'] = True
                if metadata.get('packed_q4_nibble_pairs') is True and node.attrs['k'] % 256 == 0:
                    parameters['q4_nibble_pairs'] = True
            if (family in ('ggml_routed_matvec', 'ggml_routed_matvec_batch') and encoding == 'IQ4_XS'
                    and metadata.get('packed_iq4xs_header_policy') == ROUTED_IQ4XS_HEADER_POLICY):
                parameters['iq4xs_header_words'] = True
            if (family in ('ggml_routed_matvec', 'ggml_routed_matvec_batch') and encoding == 'IQ4_XS'
                    and metadata.get('metax_iq4_byteperm') is True):
                parameters['iq4_byteperm'] = True
            if (family in ('ggml_matvec', 'ggml_matvec_batch') and encoding == 'Q8_0'
                    and metadata.get('packed_q8_scale_policy') == Q8_SCALE_BLOCKS_POLICY):
                parameters['q8_scale_blocks'] = True
                k, n = node.attrs['k'], node.attrs['n']
                # A 104-AP C550 can fill at least one CTA/AP when halving rows
                # only for this interval. This is grid supply, not occupancy.
                if (metadata.get('packed_q8_two_rows') is True and k % 256 == 0
                        and 52 <= (n + 3) // 4 < 104 and (n + 1) // 2 >= 104):
                    parameters['q8_two_rows'] = True
                    parameters['decode_leaf_grid'] = (((n + 1) // 2) * (grid[0] // ((n + 3) // 4)), 1, 1)
            if (family in ('ggml_matvec', 'ggml_matvec_batch') and encoding == 'Q6_K'
                    and metadata.get('packed_q6_tail_scale_policy') == Q6_TAIL_SCALE_POLICY
                    and node.attrs['k'] % 256 == 0):
                parameters['q6_tail_scale'] = True
            if (family in ('ggml_matvec', 'ggml_matvec_batch') and encoding == 'Q6_K'
                    and node.attrs['k'] % 256 == 0 and metadata.get('packed_q6_halfwords') is True):
                parameters['q6_halfwords'] = True
        if (family in ('ggml_matvec', 'ggml_routed_matvec', 'ggml_matvec_batch', 'ggml_routed_matvec_batch') and node.effect.is_pure
                and context.module.metadata.get('codegen_backend') == 'triton-tle'
                and getattr(context.target, 'name', None) == 'metax-c550'):
            encoding = node.attrs['encoding']
            mode = ('q8_0_f16_scale' if encoding == 'Q8_0' else 'q8_k_signed_max_f32_scale')
            source = context.module.node_map[node.inputs[0]]
            # TP=1 lowering can place a representation-preserving bridge between
            # the quantizer and the dot. Do not assume an arbitrary FP32 input
            # is a dequantized vector of integer Q8 values.
            while source.op in ('distributed.sharded_view', 'distributed.boxing', 'tensors.reshape'):
                source = context.module.node_map[source.inputs[0]]
            if (source.op == 'nn.ggml_prepare_activation' and source.attrs.get('mode') == mode
                    and encoding in ('Q8_0', 'Q6_K', 'Q5_K', 'Q4_K', 'IQ4_XS')):
                parameters['metax_prepared_q8'] = mode
        if (node.op == 'nn.ggml_prepare_activation' and node.attrs['mode'] == 'q8_0_f16_scale'
                and getattr(context.target, 'name', None) == 'metax-c550'
                and context.module.metadata.get('metax_prepare_group4') is True and grid[0] % 4 == 0):
            parameters.update(decode_leaf_grid=(grid[0] // 4, 1, 1), prepare_group4=True)
        candidates = tuple(context.configure_implementation(v,semantic_parameters=parameters)
                           for v in context.implementations(family))
        if candidates:
            return TritonCandidateProposal(candidates, candidates[0].id)
        return None
