# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the split implementation."""

from flagmega.codegen.triton.programs.pipeline_schedule_builder import (
    _PipelineSourceBuilder as _PipelineSourceBuilder,
)
from flagmega.codegen.triton.programs.pipeline_source_emit import (
    _compact_duplicate_function_actuals as _compact_duplicate_function_actuals,
    build_pipeline_source_schedule as build_pipeline_source_schedule,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    KernelEventFactory as KernelEventFactory,
    _Context as _Context,
    _append_deferred_releases as _append_deferred_releases,
    _bind_reused_ring as _bind_reused_ring,
    _collect_trip_closes as _collect_trip_closes,
    _elide_redundant_source_barriers as _elide_redundant_source_barriers,
    _execution_shared_buffers as _execution_shared_buffers,
    _fixed_context_across_calls as _fixed_context_across_calls,
    _handoff_index as _handoff_index,
    _identifier as _identifier,
    _induction_formal as _induction_formal,
    _issue_historical_attention_tiles as _issue_historical_attention_tiles,
    _join_arguments as _join_arguments,
    _post_loop_closes as _post_loop_closes,
    _reuse_entry_handoffs as _reuse_entry_handoffs,
    _reuse_straight_line_resources as _reuse_straight_line_resources,
    _same_bf16_ring as _same_bf16_ring,
    _split_drains as _split_drains,
    _stage_commits_per_trip as _stage_commits_per_trip,
    _static_bound as _static_bound,
    _substitute as _substitute,
    _top_level_region as _top_level_region,
    _trip_count as _trip_count,
    _triton_dtype as _triton_dtype,
    _workspace_geometry as _workspace_geometry,
    _wrap_around_priming as _wrap_around_priming,
    function_call_storage_roots as function_call_storage_roots,
    source_signature_probe as source_signature_probe,
)

__all__ = [
    "build_pipeline_source_schedule",
    "function_call_storage_roots",
]
