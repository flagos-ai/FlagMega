# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the split implementation."""

from flagmega.passes.functions.boundary_layout.analysis import (
    _IDENTITY_VARIANT_PENALTY as _IDENTITY_VARIANT_PENALTY,
    _LOCAL_TRANSFORM_COST_SCALE as _LOCAL_TRANSFORM_COST_SCALE,
    _collect_candidate_layouts as _collect_candidate_layouts,
    _discover_caller_output_demand as _discover_caller_output_demand,
    _discover_internal_layout as _discover_internal_layout,
    _estimate_variant_cost as _estimate_variant_cost,
    _layout_key as _layout_key,
    _positive_env_float as _positive_env_float,
    _positive_env_int as _positive_env_int,
    _select_layouts as _select_layouts,
    _sanitize_name as _sanitize_name,
)
from flagmega.passes.functions.boundary_layout.rewrite import (
    _MAX_PLANNING_ITERATIONS as _MAX_PLANNING_ITERATIONS,
    _fresh_id as _fresh_id,
    _make_adapter_node as _make_adapter_node,
    _make_compatibility_view as _make_compatibility_view,
    _narrow_snapshot_owner_demand as _narrow_snapshot_owner_demand,
    _propagate_one_iteration as _propagate_one_iteration,
    _resolve as _resolve,
    _result_type_after_layout as _result_type_after_layout,
    propagate_post_auto_distributed_function_boundary_layouts as propagate_post_auto_distributed_function_boundary_layouts,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _DISTRIBUTED_ADAPTERS as _DISTRIBUTED_ADAPTERS,
    _FunctionLayout as _FunctionLayout,
    _InputLayout as _InputLayout,
    _OutputLayout as _OutputLayout,
    _all_value_consumers_match as _all_value_consumers_match,
    _calls_by_callee as _calls_by_callee,
    _can_produce_boxing_target as _can_produce_boxing_target,
    _classify as _classify,
    _classify_types as _classify_types,
    _filter_inapplicable_layout as _filter_inapplicable_layout,
    _has_partial as _has_partial,
    _is_materializing_collective as _is_materializing_collective,
    _needs_logical_projection as _needs_logical_projection,
    _realization_op as _realization_op,
    _source_kind as _source_kind,
    _user_map as _user_map,
)

__all__ = ["propagate_post_auto_distributed_function_boundary_layouts"]
