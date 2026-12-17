# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Legality analysis for projection/cast/argmax epilogue fusion."""

from flagmega.ir.projection_logits_argmax import (
    ProjectionLogitsArgmaxMatch as ProjectionLogitsArgmaxMatch,
    scalar_row as scalar_row,
    is_projection_view as is_projection_view,
    find_projection_logits_argmax_matches as find_projection_logits_argmax_matches,
)
