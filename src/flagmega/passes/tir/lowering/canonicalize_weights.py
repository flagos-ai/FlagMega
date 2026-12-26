# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonicalize selected packed, planar, and routed weight layouts."""

from flagmega.ir import IRModule
from flagmega.passes.tir.lowering.weights.planar_q4 import (
    canonicalize_planar_q4_weights,
)
from flagmega.passes.tir.lowering.weights.planar_q4 import (
    is_planar_q4_weight_candidate as is_planar_q4_weight_candidate,
)
from flagmega.passes.tir.lowering.weights.routed_q4 import canonicalize_planar_routed_q4_weights


def canonicalize_planar_weights(module: IRModule, *, include_routed: bool = True) -> IRModule:
    """Materialize readonly layouts declared by the selected kernel dispatches."""
    if include_routed:
        module = canonicalize_planar_routed_q4_weights(module)
    return canonicalize_planar_q4_weights(module)
