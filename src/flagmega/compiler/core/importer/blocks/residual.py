# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Residual block composition and multi-stream injection."""

from flagmega.ir import DType, F


def residual_add(builder, value, delta, output_type, *, name):
    return builder.call("math.add", [value, delta], output_type, id=name)


def hyper_inject(streams, output, injection, config, *, round_residual_product=False):
    tokens = streams.type.shape[0]
    width = config.hc_count * config.hidden_size
    shape = (tokens, config.hc_count, config.hidden_size)
    inj = F.tensors.broadcast_to(F.tensors.reshape(injection, (tokens, config.hc_count, 1)), shape=shape)
    out = F.tensors.broadcast_to(F.tensors.reshape(output, (tokens, 1, config.hidden_size)), shape=shape)
    delta = F.tensors.reshape(F.math.mul(out, inj), (tokens, width))
    metadata = (
        {"round_residual_product": True}
        if round_residual_product and streams.type.dtype == DType.FLOAT32
        else None
    )
    return F.math.add(streams, delta, metadata=metadata)
