# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense and block-scaled gated feed-forward projections."""

from flagmega.ir import DType, F, get_definition, tensor_type


def gated_projection(builder, value, gate, up, output_type, *, name, encoding=None, scales=None, activation="silu"):
    if encoding is None:
        op, operands, attrs = "nn.dense_matmul_glu", [value, gate, up], {"activation": activation}
    else:
        gate_encoding, up_encoding = encoding
        op, operands = "nn.matmul_glu", [value, gate, up, *scales]
        attrs = {
            "activation": activation, "weight_block_n": 128, "weight_block_k": 128,
            "gate_weight_encoding": gate_encoding, "up_weight_encoding": up_encoding,
        }
    return builder.call(op, operands, output_type, id=name, attrs=get_definition(op).normalize_attrs(attrs))


def unit_block_scale(builder, n, k, *, node_id):
    return builder.call(
        "builtin.splat_const",
        [],
        tensor_type(DType.FLOAT32, ((n + 127) // 128, (k + 127) // 128)),
        id=node_id,
        attrs={"value": 1.0},
    )


def linear_projection(builder, value, weight, encoding, *, node_id, output_type):
    """Project ``value`` by ``weight``; native GGUF rows keep their packed storage."""
    wide = {} if output_type.dtype == value.type.dtype else {"output_data_type": output_type.dtype.value}
    if encoding is None:
        return builder.call(
            "math.matmul",
            [value, weight],
            output_type,
            id=node_id,
            attrs={"transpose_a": False, "transpose_b": True, **wide},
        )
    n = weight.type.shape[0].fixed_value
    k = value.type.shape[1].fixed_value
    scale = unit_block_scale(builder, n, k, node_id=node_id + "_scale")
    return builder.call(
        "math.block_scaled_matmul",
        [value, weight, scale],
        output_type,
        id=node_id,
        attrs={"weight_block_n": 128, "weight_block_k": 128, "weight_encoding": encoding, **wide},
    )


def top_k_routes(logits, count, *, prefix=None, index_dtype=None, score_shape=None):
    """Select and renormalize routes while preserving each row's token domain."""
    def name(suffix):
        return f"{prefix}_{suffix}" if prefix is not None else None

    probabilities = F.nn.softmax(logits, axis=-1, name=name("softmax"))
    attrs = {} if index_dtype is None else {"index_dtype": index_dtype}
    top = F.tensors.top_k(probabilities, k=count, name=name("top_k"), **attrs)
    scores, indices = F.tensors.get_items(top, 0, 1, name_prefix=prefix)
    total = F.math.reduce_sum(scores, axes=(-1,), keep_dims=True)
    shape = (logits.type.shape[0], count) if score_shape is None else score_shape
    weights = F.math.div(scores, F.tensors.broadcast_to(total, shape=shape), name=name("weights"))
    return weights, indices
