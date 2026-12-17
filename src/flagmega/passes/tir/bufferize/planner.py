# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the split implementation."""

from flagmega.passes.tir.bufferize.arena_allocator import (
    _align_up as _align_up,
    _component_nbytes as _component_nbytes,
    _component_shape as _component_shape,
    _dense_strides as _dense_strides,
    _is_scalar_constant as _is_scalar_constant,
    _physical_nbytes as _physical_nbytes,
    _place_shared_pipeline_workspaces as _place_shared_pipeline_workspaces,
)
from flagmega.passes.tir.bufferize.liveness import (
    _canonical_global_values as _canonical_global_values,
    _descriptor_matches_type as _descriptor_matches_type,
    _distributed_storage_kind as _distributed_storage_kind,
    _field_binding as _field_binding,
    _finite_dimension as _finite_dimension,
    _function_argument_leaf_requirements as _function_argument_leaf_requirements,
    _leaf_types as _leaf_types,
    _maximum_shape as _maximum_shape,
    _metadata_only_structural_values as _metadata_only_structural_values,
    _tensor_type as _tensor_type,
    _top_level_leaf_indices as _top_level_leaf_indices,
)
from flagmega.passes.tir.bufferize.plan_builder import (
    BufferPlanner as BufferPlanner,
    BufferizationOptions as BufferizationOptions,
    _is_parameter_bank as _is_parameter_bank,
    plan_buffers as plan_buffers,
)

__all__ = ["BufferPlanner", "BufferizationOptions", "plan_buffers"]
