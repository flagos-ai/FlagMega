# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Convolution at the input boundary of a recurrent attention block."""

from flagmega.ir import F


def gdn_convolution(qkv, view, weight, *, kernel_size, name, output_view=None):
    operands = (qkv, view, weight) if output_view is None else (qkv, view, weight, output_view)
    return F.nn.gated_delta_net_convolution(*operands, conv_kernel_size=kernel_size, name=name)
