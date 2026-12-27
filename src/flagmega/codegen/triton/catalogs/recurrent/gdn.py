# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Masked owner-row state prefetch profiles for recurrent GDN."""

from flagmega.codegen.triton.implementation import TritonImplementation


def gdn_sm120_implementations():
    facts = {
        "required_codegen_backend": "triton",
        "internal_grid_barriers": 0,
        "launch_geometry": {"num_warps": (2, 4, 8), "maxnreg": (48, 64, 80)},
    }
    yield TritonImplementation(
        "tir.gdn_convolution.sm120_conv_l2", "gdn_convolution", "sm120_conv_l2",
        {"tile_channels": 128, "num_warps": 4, "maxnreg": 64},
        contract={"kernel_scheme": "conv_l2"}, facts=facts,
    )
