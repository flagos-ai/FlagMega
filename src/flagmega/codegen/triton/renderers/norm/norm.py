# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Norm call rendering for bufferized Triton."""

from __future__ import annotations

from flagmega.codegen.triton.families.layout.norm import (
    _norm_apply_parameter_offset as _norm_apply_parameter_offset,
)
from flagmega.codegen.triton.families.norm import _rms_norm_call as _rms_norm_call
from flagmega.codegen.triton.renderers.norm.norm_apply import _gated_norm_apply_call as _gated_norm_apply_call
from flagmega.codegen.triton.renderers.norm.norm_apply import _norm_apply_call as _norm_apply_call
from flagmega.codegen.triton.renderers.norm.norm_apply import _norm_apply_context as _norm_apply_context
from flagmega.codegen.triton.renderers.norm.norm_apply import (
    _validate_corex_norm_apply_tiles as _validate_corex_norm_apply_tiles,
)
from flagmega.codegen.triton.renderers.norm.norm_stats import (
    _canonical_norm_stats_execution_active as _canonical_norm_stats_execution_active,
)
from flagmega.codegen.triton.renderers.norm.norm_stats import (
    _complete_norm_stats_placement as _complete_norm_stats_placement,
)
from flagmega.codegen.triton.renderers.norm.norm_stats import _norm_stats_call as _norm_stats_call
from flagmega.codegen.triton.renderers.norm.norm_stats import (
    _validate_corex_norm_stats_tiles as _validate_corex_norm_stats_tiles,
)
