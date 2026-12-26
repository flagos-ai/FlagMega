# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense and block-scaled gated feed-forward projections."""

from flagmega.ir import DType, F, tensor_type
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements
from flagmega.ir.functional import construction_scope


def gated_projection(
    builder,
    value,
    gate,
    up,
    output_type,
    *,
    name,
    encoding=None,
    scales=None,
    activation="silu",
    weight_block_n=128,
    weight_block_k=128,
):
    gate_encoding, up_encoding = (None, None) if encoding is None else encoding
    with construction_scope(builder):
        if scales is not None:
            return scaled_gate_up(
                value,
                gate,
                up,
                *scales,
                activation=activation,
                weight_block_n=weight_block_n,
                weight_block_k=weight_block_k,
                gate_weight_encoding=gate_encoding,
                up_weight_encoding=up_encoding,
                output_data_type=output_type.dtype,
                name=name,
            )
        return dense_gate_up(value, gate, up, activation=activation, output_data_type=output_type.dtype, name=name)


def dense_gate_up(
    value, gate, up, *, activation="silu", output_data_type=None, name=None, gate_clamp_max=None, up_clamp=None
):
    return _gate_product(
        F.math.matmul(value, gate, transpose_b=True, output_data_type=output_data_type),
        F.math.matmul(value, up, transpose_b=True, output_data_type=output_data_type),
        activation,
        name,
        gate_clamp_max,
        up_clamp,
    )


def _gate_product(gate, up, activation, name, gate_clamp_max=None, up_clamp=None):
    if gate_clamp_max is not None:
        gate = F.math.clamp(gate, maximum=gate_clamp_max)
    if up_clamp is not None:
        up = F.math.clamp(up, minimum=-up_clamp, maximum=up_clamp)
    if activation == "silu":
        gate = F.math.silu(gate)
    elif activation == "gelu":
        raise ValueError("A GELU FFN requires a GELU expression.")
    elif activation != "identity":
        raise ValueError(f"Unknown gated projection activation {activation!r}.")
    return F.math.mul(gate, up, name=name)


def unit_block_scale(builder, n, k, *, node_id):
    return builder.call(
        "builtin.splat_const",
        [],
        tensor_type(DType.FLOAT32, ((n + 127) // 128, (k + 127) // 128)),
        id=node_id,
        attrs={"value": 1.0},
    )


def encoded_weight(
    weight, *, dtype, encoding=None, scales=None, block_n=1, block_k=None, dequant_dtype=None, global_scale=1.0
):
    if encoding in BLOCK_BYTES:
        width = weight.type.shape[-1].fixed_value // BLOCK_BYTES[encoding] * block_elements(encoding)
        # Native row blocks contain their own scales.
        return F.tensors.quantize(
            weight,
            encoding="q4_0" if encoding == "Q4_0X8" else encoding.lower(),
            logical_dtype=dtype,
            logical_width=width,
            native_encoding=encoding,
        )
    if scales is None:
        return weight
    nvfp4 = encoding == "NVFP4"
    width = weight.type.shape[-1].fixed_value
    return F.tensors.quantize(
        weight,
        scales,
        encoding="nvfp4" if nvfp4 else "block_fp8",
        logical_dtype=dtype,
        logical_width=width * 2 if nvfp4 else width,
        scale_block=(block_n, block_k),
        dequant_dtype=dequant_dtype,
        global_scale=global_scale,
    )


def scaled_projection(
    value,
    weight,
    scales,
    *,
    weight_block_n,
    weight_block_k,
    weight_encoding=None,
    output_data_type=None,
    activation_quantization=None,
    weight_dequant_dtype=None,
    name=None,
):
    rhs = encoded_weight(
        weight,
        dtype=value.type.dtype,
        encoding=weight_encoding,
        scales=scales,
        block_n=weight_block_n,
        block_k=weight_block_k,
        dequant_dtype=weight_dequant_dtype,
    )
    mode = activation_quantization
    if mode is None:
        dynamic_fp8 = scales is not None and weight_encoding not in BLOCK_BYTES and weight_encoding != "NVFP4"
        mode = "dynamic_fp8" if dynamic_fp8 else "none"
    return F.math.matmul(
        value,
        rhs,
        transpose_b=True,
        output_data_type=output_data_type,
        activation_quantization=mode,
        name=name,
    )


def scaled_gate_up(
    value,
    gate,
    up,
    gate_scale,
    up_scale,
    *,
    activation="silu",
    weight_block_n,
    weight_block_k,
    gate_weight_encoding=None,
    up_weight_encoding=None,
    output_data_type=None,
    activation_quantization=None,
    weight_dequant_dtype=None,
    name=None,
    gate_clamp_max=None,
    up_clamp=None,
    **projection_options,
):
    return _gate_product(
        scaled_projection(
            value,
            gate,
            gate_scale,
            weight_block_n=weight_block_n,
            weight_block_k=weight_block_k,
            weight_encoding=gate_weight_encoding,
            output_data_type=output_data_type,
            activation_quantization=activation_quantization,
            weight_dequant_dtype=weight_dequant_dtype,
        ),
        scaled_projection(
            value,
            up,
            up_scale,
            weight_block_n=weight_block_n,
            weight_block_k=weight_block_k,
            weight_encoding=up_weight_encoding,
            output_data_type=output_data_type,
            activation_quantization=activation_quantization,
            weight_dequant_dtype=weight_dequant_dtype,
        ),
        activation,
        name,
        gate_clamp_max,
        up_clamp,
    )


def linear_projection(builder, value, weight, encoding, *, node_id, output_type):
    """Project values by dense weights or native GGUF rows."""
    with construction_scope(builder):
        rhs = encoded_weight(weight, dtype=value.type.dtype, encoding=encoding)
        return F.math.matmul(value, rhs, transpose_b=True, output_data_type=output_type.dtype, name=node_id)


def top_k_routes(logits, count, *, prefix=None, index_dtype=None, score_shape=None):
    """Return normalized route weights and the selected expert indices."""
    route = F.nn.moe_route(logits, topk=count, name=prefix)
    indices, weights = F.tensors.get_items(route, 0, 1, name_prefix=prefix)
    if index_dtype is not None and index_dtype not in (DType.INT32, "int32"):
        indices = F.tensors.cast(indices, index_dtype)
    if score_shape is not None and weights.type.shape != tuple(score_shape):
        weights = F.tensors.reshape(weights, score_shape)
    return weights, indices


def expert_mlp(value, ids, scores, gate, up, down, *, dtype=None, name=None, activation_limit=None):
    gate = F.nn.grouped_matmul(value, gate, ids, dtype=dtype)
    up = F.nn.grouped_matmul(value, up, ids, dtype=dtype)
    if activation_limit is not None:
        gate = F.math.clamp(gate, maximum=activation_limit)
        up = F.math.clamp(up, minimum=-activation_limit, maximum=activation_limit)
    hidden = F.math.mul(F.math.silu(gate), up)
    projected = F.nn.grouped_matmul(hidden, down, ids, dtype=dtype)
    return F.nn.moe_combine(projected, scores, name=name)


def native_expert_mlp(
    value,
    router,
    gate,
    up,
    down,
    *,
    top_k,
    gate_encoding,
    up_encoding,
    down_encoding,
    name=None,
    bias=None,
    normalize=True,
    scoring="softmax",
    scaling=1.0,
    shared=None,
    shared_router=None,
):
    wide = F.tensors.cast(value, "float32")
    router = F.tensors.cast(router, "float32")
    logits = F.math.matmul(wide, router, transpose_b=True)
    operands = (logits,) if bias is None else (logits, F.tensors.cast(bias, "float32"))
    route = F.nn.moe_route(*operands, topk=top_k, normalize=normalize, score_fn=scoring, weight_scale=scaling)
    ids, scores = F.tensors.get_items(route, 0, 1)
    banks = tuple(
        encoded_weight(bank, dtype=value.type.dtype, encoding=encoding)
        for bank, encoding in (
            (gate, gate_encoding),
            (up, up_encoding),
            (down, down_encoding),
        )
    )
    routed = expert_mlp(value, ids, scores, *banks, name=name if shared is None else None)
    if shared is None:
        return routed
    if shared_router is not None:
        weight = F.tensors.reshape(shared_router, (1, value.type.shape[-1]))
        weight = F.tensors.cast(weight, value.type.dtype)
        coefficient = F.math.sigmoid(F.math.matmul(value, weight, transpose_b=True))
        shared = F.math.mul(shared, F.tensors.broadcast_to(coefficient, shape=shared.type.shape))
    return F.math.add(routed, F.tensors.cast(shared, routed.type.dtype), name=name)


def unpack_expert_rows(bank, hidden_size, intermediate_size, gate_encoding, down_encoding):
    from flagmega.ir.formats.quantized import packed_expert_layout

    gate_row, down_row, down_offset, total = packed_expert_layout(
        hidden_size,
        intermediate_size,
        gate_encoding,
        down_encoding,
    )
    experts = bank.type.shape[0]
    gate_up = F.tensors.slice(bank, starts=(0,), ends=(down_offset,), axes=(-1,))
    gate_up = F.tensors.reshape(gate_up, (experts, intermediate_size, 2, gate_row))
    gate, up = (
        F.tensors.reshape(
            F.tensors.slice(gate_up, starts=(part,), ends=(part + 1,), axes=(2,)),
            (experts, intermediate_size, gate_row),
        )
        for part in range(2)
    )
    down = F.tensors.slice(bank, starts=(down_offset,), ends=(total,), axes=(-1,))
    return gate, up, F.tensors.reshape(down, (experts, hidden_size, down_row))
