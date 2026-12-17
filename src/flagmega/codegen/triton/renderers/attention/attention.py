# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the split implementation."""

from flagmega.codegen.triton.renderers.attention.cache_update import (
    _cache_update_call as _cache_update_call,
)
from flagmega.codegen.triton.renderers.attention.dsa import (
    _dsa_paged_attention_call as _dsa_paged_attention_call,
    _head_window_pointer as _head_window_pointer,
)
from flagmega.codegen.triton.renderers.attention.indexer import (
    _dsa_indexer_call as _dsa_indexer_call,
    _qsa_indexer_call as _qsa_indexer_call,
)
from flagmega.codegen.triton.renderers.attention.layout import (
    _aligned_parameter_offset as _aligned_parameter_offset,
    _attention_layout as _attention_layout,
    _attention_result_access as _attention_result_access,
    _attention_scalar_coordinates as _attention_scalar_coordinates,
    _attention_scalar_coordinates_from_kinds as _attention_scalar_coordinates_from_kinds,
    _attention_scalar_domain as _attention_scalar_domain,
    _attention_scalar_shape as _attention_scalar_shape,
    _normalized_axis as _normalized_axis,
    _owner_local_attention_offset as _owner_local_attention_offset,
    _owner_slices as _owner_slices,
    _paged_cache_scalar_offset as _paged_cache_scalar_offset,
    _qkv_norm_rope_context as _qkv_norm_rope_context,
)
from flagmega.codegen.triton.renderers.attention.paged_combine import (
    _paged_attention_combine_call as _paged_attention_combine_call,
    _paged_attention_gated_combine_call as _paged_attention_gated_combine_call,
)
from flagmega.codegen.triton.renderers.attention.paged_decode import (
    _gqa_decode_attn_call as _gqa_decode_attn_call,
    _ordinary_paged_attention_call as _ordinary_paged_attention_call,
)
from flagmega.codegen.triton.renderers.attention.paged_partial import (
    _COMPACT_CONTEXT_SHARD_LIMIT as _COMPACT_CONTEXT_SHARD_LIMIT,
    _compact_context_shards as _compact_context_shards,
    _paged_attention_partial_call as _paged_attention_partial_call,
    _verify_paged_attention_mma_head_rows as _verify_paged_attention_mma_head_rows,
)
from flagmega.codegen.triton.renderers.attention.qkv_cache import (
    _encode_qkv_rope_with_cache as _encode_qkv_rope_with_cache,
    _gather_reduce_qkv_statistics_call as _gather_reduce_qkv_statistics_call,
    _qkv_rope_with_cache_call as _qkv_rope_with_cache_call,
    packed_qkv_cache_front_call as packed_qkv_cache_front_call,
)
from flagmega.codegen.triton.renderers.attention.rope import (
    _rms_norm_rope_call as _rms_norm_rope_call,
    _rope_call as _rope_call,
    _rotary_embedding_call as _rotary_embedding_call,
)
