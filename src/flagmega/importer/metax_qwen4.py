# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Direct-GGUF compile recipe for Qwen4 decode on the MetaX C550."""

from dataclasses import replace
from pathlib import Path

from flagmega.errors import CheckpointError, IRSchemaError
from flagmega.importer.qwen4 import Qwen4ModelImporter
from flagmega.importer.qwen4_checkpoint import Qwen4GGUFCheckpoint
from flagmega.targets.metax.compile_options import C550LoweringOptions


def import_decode(model, options, *, draft_steps, context):
    """Import an independent one-token target or a two-draft speculative round."""
    if (options.target, options.codegen_backend) != ('metax-c550', 'triton-tle'):
        raise IRSchemaError('Qwen4 decode requires --target metax-c550 --codegen-backend triton-tle.')
    if context < 256 or context % 256:
        raise IRSchemaError('Qwen4 decode context must be a positive multiple of 256.')
    source = Path(model)
    if source.is_dir():
        shards = sorted(source.glob('*-00001-of-00002.gguf'))
        if len(shards) != 1:
            raise CheckpointError('Expected exactly one first shard in the Qwen4 GGUF directory.')
        source = shards[0]
    speculative = draft_steps == 2
    checkpoint = Qwen4GGUFCheckpoint(source, include_mtp=True)
    identity = checkpoint.cache_identity(checkpoint.keys)
    module = Qwen4ModelImporter(
        checkpoint, revision='compact-decode', context=context,
        mtp_phase='round' if speculative else 'target', mtp_steps=draft_steps,
        fuse_hc_norm_prepare=True, qwen4_grouped_moe=True,
        qwen4_fuse_hc_b1=True, qwen4_fuse_hc_b2=True,
        qwen4_split_hc_q8k=True, qwen4_dual_gdn_tickets=True,
    ).import_module()
    if module.metadata['imported_layer_indices'] != tuple(range(41 if speculative else 40)):
        raise IRSchemaError('Unexpected Qwen4 layer inventory for the selected decode phase.')
    metadata = dict(
        native_gguf_source_identity=identity,
        metax_decode_leaf_geometry=True, metax_narrow_routed_q5_down=True,
        metax_q5_dense_siblings=True, metax_long_ready_window=True,
        metax_router_critical_first=True,
    )
    if speculative:
        metadata.update(
            metax_nextn_hc_down_dual=True, metax_nextn_hc_up_dual=True,
            metax_grouped_moe_prepare_tickets=True, metax_grouped_moe_router_tickets=True, metax_grouped_moe_q48_fusion=True,
            metax_gdn_qkv_conv_fusion=True, metax_moe_down_nw2=True, metax_nextn_moe_pair=True,
            metax_main_concat_q8k=True, metax_hc_up_nw8=True, metax_grouped_moe_g1_fusion=True,
            metax_nextn_hc_norm_parts=2, metax_nextn_router_density=True, metax_catchup_hc_up=True,
            metax_iq4_byteperm_coefficients=True, metax_nextn_projection_schedule=True, metax_nextn_schedule='head',
            metax_ple_copy_folding=True, metax_nextn_projection_schedule_qsa_write=True, metax_catchup_schedule=True,
            metax_nextn_q5_header=True, metax_grouped_moe_g1_stream=True, metax_nextn_eh_projection=True,
            metax_nextn_attention=True, metax_nextn_hc_header=True, metax_head_schedule_head=True,
            metax_grouped_moe_q48='12div', metax_nextn_router_topk=True,
        )
    lowering = C550LoweringOptions(
        metax_readonly_layout=True, metax_soa_batch_pair=True, metax_soa_mma=True,
        metax_register_capped=True,
        metax_independent_launches=True, metax_head_xpose=True, metax_dense_xpose=True,
        metax_grouped_xpose=True, metax_q8_xpose_pair=True, metax_wide_q5_xpose=True,
        metax_q5_bounded=True, metax_soa_panel16=True, metax_head_partials=832,
        metax_q5_mtile=True, packed_q5k_header_words=True, packed_routed_q4k_header_words=True,
        packed_routed_iq4xs_header_words=True, metax_iq4_byteperm=True, metax_add_mul_regions=True,
        packed_q8_scale_blocks=True, packed_q8_two_rows=True, metax_compact_rhs=True,
        metax_compact_rhs_replan=True, metax_routed_pair=True, metax_compact_q8=True,
        metax_compact_q8_integer=True, metax_compact_q8_cuda_round=True,
        packed_q6_halfwords=True, packed_q5_nibble_pairs=True, packed_q4_nibble_pairs=True,
        metax_gated_prepare=True, metax_rope_kv_write=True,
    )
    options = replace(options, bufferize_opt_level=options.bufferize_opt_level or 'optimized',
                      c550_lowering=lowering)
    return replace(module, metadata={**module.metadata, **metadata}), options, checkpoint
