# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pack/de-vectorize propagation rules."""

from flagmega.passes.vectorize.rules.propagation.binary import binary_propagation_rules
from flagmega.passes.vectorize.rules.propagation.broadcast import broadcast_propagation_rules
from flagmega.passes.vectorize.rules.propagation.concat import concat_propagation_rules
from flagmega.passes.vectorize.rules.propagation.fold import fold_boundary_rules
from flagmega.passes.vectorize.rules.propagation.layout import layout_propagation_rules
from flagmega.passes.vectorize.rules.propagation.reshape import reshape_propagation_rules
from flagmega.passes.vectorize.rules.propagation.slice import slice_propagation_rules
from flagmega.passes.vectorize.rules.propagation.unary import unary_propagation_rules


def propagation_rules():
    return (
        *binary_propagation_rules(),
        *unary_propagation_rules(),
        *concat_propagation_rules(),
        *layout_propagation_rules(),
        *slice_propagation_rules(),
        *broadcast_propagation_rules(),
        *reshape_propagation_rules(),
        *fold_boundary_rules(),
    )


__all__ = [
    "binary_propagation_rules",
    "concat_propagation_rules",
    "fold_boundary_rules",
    "layout_propagation_rules",
    "propagation_rules",
    "reshape_propagation_rules",
    "slice_propagation_rules",
    "broadcast_propagation_rules",
    "unary_propagation_rules",
]
