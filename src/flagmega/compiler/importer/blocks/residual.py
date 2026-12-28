# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Residual block composition and multi-stream injection."""

from flagmega.ir import DType, F


def residual_add(builder, value, delta, output_type, *, name):
    return builder.call("math.add", [value, delta], output_type, id=name)


def hyper_inject(streams, output, injection, config, *, round_residual_product=False):
    tokens = streams.type.shape[0]
    if streams.type.dtype == DType.FLOAT32:
        width = config.hidden_size
        contributions = tuple(
            F.math.mul(output, F.tensors.broadcast_to(
                F.tensors.slice(injection, starts=(i,), ends=(i + 1,), axes=(-1,)), shape=(tokens, width),
            ))
            for i in range(config.hc_count)
        )
        metadata = {"round_residual_product": True} if round_residual_product else None
        return F.math.add(streams, F.tensors.concat(*contributions, axis=-1), metadata=metadata)
    shape = (tokens, config.hc_count, config.hidden_size)
    injection = F.tensors.broadcast_to(F.tensors.reshape(injection, (tokens, config.hc_count, 1)), shape=shape)
    output = F.tensors.reshape(F.tensors.concat(*((output,) * config.hc_count), axis=-1), shape)
    return F.math.add(streams, F.tensors.reshape(F.math.mul(injection, output), (tokens, config.hc_width)))
