# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the split implementation."""

from flagmega.compiler.core.codegen.triton.families.bindings.attention.layout import (
    _aligned_parameter_offset as _aligned_parameter_offset,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.layout import (
    _attention_layout as _attention_layout,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.layout import (
    _attention_result_access as _attention_result_access,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.layout import (
    _attention_scalar_coordinates as _attention_scalar_coordinates,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.layout import (
    _attention_scalar_coordinates_from_kinds as _attention_scalar_coordinates_from_kinds,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.layout import (
    _attention_scalar_domain as _attention_scalar_domain,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.layout import (
    _attention_scalar_shape as _attention_scalar_shape,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.layout import (
    _normalized_axis as _normalized_axis,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.layout import (
    _owner_local_attention_offset as _owner_local_attention_offset,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.layout import (
    _owner_slices as _owner_slices,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.layout import (
    _paged_cache_scalar_offset as _paged_cache_scalar_offset,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.paged_combine import (
    _paged_attention_combine_call as _paged_attention_combine_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.paged_combine import (
    _paged_attention_gated_combine_call as _paged_attention_gated_combine_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.paged_decode import (
    _ordinary_paged_attention_call as _ordinary_paged_attention_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.paged_partial import (
    _COMPACT_CONTEXT_SHARD_LIMIT as _COMPACT_CONTEXT_SHARD_LIMIT,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.paged_partial import (
    _compact_context_shards as _compact_context_shards,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.paged_partial import (
    _paged_attention_partial_call as _paged_attention_partial_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.paged_partial import (
    _verify_paged_attention_mma_head_rows as _verify_paged_attention_mma_head_rows,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.rope import (
    _rotary_embedding_call as _rotary_embedding_call,
)
from flagmega.compiler.core.codegen.triton.families.kv_cache import (
    _cache_update_call as _cache_update_call,
)
