# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target support for block-scaled numerical profiles."""

from flagmega.ir.ops._compute_profile import compute_profile_supports_target
from flagmega.ir.ops.math._block_scaled import Q8_1_RNE, RECIPROCAL_FP8_QUANTIZATION


def block_scaled_precision_supports_target(attrs, platform, architecture):
    if not compute_profile_supports_target(attrs, platform, architecture):
        return False
    if attrs.get("activation_quantization") == Q8_1_RNE:
        # Implemented by RDNA native IQ4_XS templates only.
        return platform == "amd"
    return (attrs.get("activation_quantization") != RECIPROCAL_FP8_QUANTIZATION
            or (platform == "nvidia" and architecture == "sm90"))
