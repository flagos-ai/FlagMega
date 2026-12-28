# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Qwen4 decoder dataflow, including HC, PLE, GDN, QSA and MoE."""

from __future__ import annotations

from flagmega.compiler.importer.blocks.ffn import scaled_projection
from flagmega.compiler.importer.blocks.residual import hyper_inject as hyper_inject
from flagmega.compiler.importer.models.qwen3_5.decoder import linear as dense_linear
from flagmega.compiler.importer.models.qwen4_moe.attention import full_attention as full_attention
from flagmega.compiler.importer.models.qwen4_moe.attention import linear_attention as linear_attention
from flagmega.compiler.importer.models.qwen4_moe.experts import dense_shared_expert as dense_shared_expert
from flagmega.compiler.importer.models.qwen4_moe.experts import packed_moe as packed_moe
from flagmega.ir import DType, F, tensor_type
from flagmega.ir.formats.block_scaled import GGML_Q8_1_WEIGHTS
from flagmega.ir.formats.quantized import block_elements

INT8_BLOCK_K = 128


#: Token rows from which a projection is a prefill GEMM rather than a GEMV per row.
PREFILL_MIN_TOKENS = 16


def _fixed_tokens(value) -> int | None:
    dim = value.type.shape[0]
    return dim.fixed_value if dim.is_fixed else None


def int8_block_k(codes, scales):
    width = codes.type.shape[1].fixed_value
    groups = scales.type.shape[1].fixed_value
    return width // groups if width % groups == 0 and width // groups in (32, 128) else INT8_BLOCK_K


def linear(value, weight, *, name=None, output_dtype=None, float_activation=False,
           matrix_cores=True):
    if isinstance(weight, tuple):
        codes, scales = weight
        nvfp4 = scales.type.dtype == DType.UINT8
        return scaled_projection(value, codes, scales, weight_block_n=1,
                                          weight_block_k=16 if nvfp4 else int8_block_k(codes, scales),
                                          weight_encoding="NVFP4" if nvfp4 else None,
                                          activation_quantization="none", output_data_type=output_dtype, name=name)
    encoding = weight.metadata.get("gguf_encoding")
    if encoding is None:
        if weight.metadata.get("bf16_weight_fp32_gemv"):
            if value.type.shape[0].value != 1:
                value = F.tensors.cast(value, DType.FLOAT32)
            return F.math.matmul(F.tensors.cast(value, DType.FLOAT32), F.tensors.cast(weight, DType.FLOAT32),
                                 transpose_b=True, output_data_type=output_dtype, name=name)
        if value.type.dtype != weight.type.dtype:
            weight = F.tensors.cast(weight, value.type.dtype)
        fixed = _fixed_tokens(value)
        if value.type.dtype == DType.FLOAT32 and fixed is not None:
            rows, width = (dim.fixed_value for dim in weight.type.shape)
            if fixed == 1:
                operands = F.tensors.broadcast_to(value, shape=(rows, width))
                products = F.math.mul(operands, weight)
                dots = F.math.reduce_sum(products, axes=(-1,), keep_dims=False)
                return F.tensors.reshape(dots, (1, rows), name=name)
            if fixed >= PREFILL_MIN_TOKENS and rows == 1:
                # A one-row weight over a prefill chunk: each token's dot product is a row reduction.
                operands = F.tensors.broadcast_to(F.tensors.cast(weight, "float32"), shape=(fixed, width))
                return F.math.reduce_sum(F.math.mul(value, operands), axes=(-1,), keep_dims=True, name=name)
            if fixed >= PREFILL_MIN_TOKENS:
                # A prefill chunk is one matrix product; short steps keep the per-row form decode uses.
                return F.math.matmul(value, weight, transpose_b=True, output_data_type="float32", name=name)
            operands = F.tensors.broadcast_to(F.tensors.reshape(value, (fixed, 1, width)), shape=(fixed, rows, width))
            products = F.math.mul(operands, F.tensors.broadcast_to(weight, shape=(fixed, rows, width)))
            return F.math.reduce_sum(products, axes=(-1,), keep_dims=False, name=name)
        return dense_linear(value, weight, name=name, output_dtype=output_dtype)
    n, k = weight.type.shape[0].fixed_value, value.type.shape[1].fixed_value
    block = block_elements(encoding)
    scale = F.builtin.splat_const(tensor_type("float32", (n, k // block)), 1.0)
    fixed = _fixed_tokens(value)
    if encoding == "Q4_0X8" and matrix_cores and fixed is not None and fixed >= PREFILL_MIN_TOKENS:
        # A prefill chunk multiplies FP16 operands on the matrix cores (see FP16_OPERANDS); the
        # activation is stored in FP16 once, which the FP16 operand rounding leaves unchanged.
        quantization = "fp16_operands"
        if value.type.dtype != DType.FLOAT16:
            output_dtype = output_dtype or value.type.dtype.value
            # A projection of one column tile reads each activation once and rounds it as it loads.
            if not 256 < n <= 272:
                value = F.tensors.cast(value, DType.FLOAT16)
    elif float_activation:
        quantization = "none"
    else:
        quantization = weight.metadata.get("gguf_activation_quantization", _gguf_activation_quantization(encoding))
    return scaled_projection(value, weight, scale, weight_block_n=1, weight_block_k=block,
                                      weight_encoding=encoding, name=name, output_data_type=output_dtype,
                                      activation_quantization=quantization)


def _gguf_activation_quantization(encoding, *, default="dynamic_fp8"):
    if encoding == "IQ4_XS":
        return "ggml_q8_1_fp32"
    if encoding == "Q5_K":
        return "ggml_q8_1_ds4"
    return "ggml_q8_1" if encoding in GGML_Q8_1_WEIGHTS else default


def feature_slice(value, start, stop, *, name=None):
    return F.tensors.slice(value, starts=(start,), ends=(stop,), axes=(-1,), name=name)


def weight_rows(weight, start, stop):
    """Rows ``start:stop`` of an encoded weight matrix, which each hold whole blocks."""
    return F.tensors.slice(weight, starts=(start,), ends=(stop,), axes=(0,),
                           metadata={"gguf_encoding": weight.metadata["gguf_encoding"]})


def scaled(value, factor):
    shape = value.type.shape
    if all(dim.is_fixed for dim in shape):
        scale = F.builtin.splat_const(value.type, factor)
    else:
        const = F.builtin.splat_const(tensor_type(value.type.dtype, (1,) * len(shape)), factor)
        scale = F.tensors.broadcast_to(const, shape=shape, metadata={"defer_constant_materialization": True})
    return F.math.mul(value, scale)


def grouped_norm(value, weight, config, *, name):
    return _grouped_norm(value, weight, config.hc_count, config.hidden_size, config.epsilon, name=name)


def _grouped_norm(value, weight, count, hidden, epsilon, *, name):
    tokens = value.type.shape[0]
    groups = (tokens, count, hidden)
    value = F.tensors.reshape(value, groups)
    ones = F.builtin.splat_const(tensor_type("float32", (hidden,)), 1.0)
    normalized = F.nn.rms_norm(F.tensors.cast(value, "float32"), ones, epsilon=epsilon, weight_bias=0)
    affine = F.tensors.cast(F.tensors.reshape(weight, (1, count, hidden)), "float32")
    scale = F.math.add(affine, F.builtin.splat_const(affine.type, 1.0))
    if tokens.value != 1:
        scale = F.tensors.broadcast_to(scale, shape=groups, metadata={"defer_constant_materialization": True})
    return F.tensors.cast(F.math.mul(normalized, scale), value.type.dtype, name=name)


def hyper_mix(streams, weights, config, *, inject, prefix, name=None):
    def w(key):
        return weights[f"{prefix}.{key}.weight"]
    merged = weights.get(f"{prefix}.input_mix_weight_down_inject.weight")
    args = (streams, w("hc_norm"), w("input_mix_weight_down") if merged is None else merged,
            w("input_mix_weight_up"), w("block_inject_weight") if inject and merged is None else None)
    attrs = dict(hc_count=config.hc_count, epsilon=config.epsilon, stream_scale=1 / config.hc_count,
                 mix_product_cast_dtype="float32", collapsed_dtype=streams.type.dtype.value, injection_scale=2)
    name = name or prefix
    return hyper_mix_primitives(*args, **attrs, name=name,
                                down_rows=config.hc_lowrank if merged is not None else None)


def hyper_mix_primitives(streams, norm_weight, down_weight, up_weight, injection_weight, *,
                         hc_count, epsilon, stream_scale, mix_product_cast_dtype, collapsed_dtype,
                         injection_scale, name, down_rows=None):
    """Build the original primitive dataflow from the Qwen4 HC attributes."""
    width = streams.type.shape[-1].fixed_value
    hidden = width // hc_count
    norm = _grouped_norm(streams, norm_weight, hc_count, hidden, epsilon, name=f"{name}_norm")
    tokens = streams.type.shape[0]
    flat = F.tensors.reshape(norm, (tokens, width))
    down = linear(flat, down_weight, name=f"{name}_down")
    injection = None
    if down_rows is not None:
        down, injection = feature_slice(down, 0, down_rows), feature_slice(down, down_rows, None)
    down = F.math.silu(scaled(down, stream_scale))
    gate = F.math.sigmoid(linear(down, up_weight, name=f"{name}_up"))
    gate = F.tensors.reshape(gate, (tokens, hc_count, hidden))
    weighted = F.tensors.cast(F.math.mul(norm, gate), mix_product_cast_dtype)
    mixed = F.math.reduce_sum(weighted, axes=(1,), keep_dims=False)
    mixed = F.tensors.cast(scaled(mixed, stream_scale), collapsed_dtype, name=f"{name}_mixed")
    if injection_weight is not None:
        injection = linear(flat, injection_weight, name=f"{name}_inject_projection")
    if injection is None:
        return mixed, None
    return mixed, scaled(F.math.sigmoid(scaled(injection, stream_scale)), injection_scale)


def ple(streams, embedding, history, weights, config, *, prefix, kept_rows=None, return_steps=False):
    def w(key):
        return weights[f"ple.{key}.weight"]
    tokens = streams.type.shape[0]
    output_dtype = streams.type.dtype.value if streams.type.dtype != embedding.type.dtype else None
    key = grouped_norm(linear(embedding, w("key_proj"), output_dtype=output_dtype),
                       w("norm_key"), config, name=f"{prefix}_key")
    query = grouped_norm(streams, w("norm_query"), config, name=f"{prefix}_query")
    value = linear(embedding, w("value_proj"), name=f"{prefix}_value", output_dtype=output_dtype)
    dot = F.math.reduce_sum(F.tensors.cast(F.math.mul(key, query), "float32"), axes=(-1,), keep_dims=False)
    gate = F.math.signed_root_sigmoid(scaled(F.tensors.cast(dot, streams.type.dtype), config.hidden_size**-0.5))
    shape = (tokens, config.hc_count, config.hidden_size)
    gate = F.tensors.broadcast_to(F.tensors.reshape(gate, (tokens, config.hc_count, 1)), shape=shape)
    value = F.tensors.reshape(F.tensors.concat(*((value,) * config.hc_count), axis=-1), shape)
    raw = F.tensors.reshape(F.math.mul(gate, value), (tokens, config.hc_width))
    normalized = grouped_norm(raw, w("norm_conv"), config, name=f"{prefix}_conv_norm")
    normalized = F.tensors.reshape(normalized, (tokens, config.hc_width))
    convolution = F.nn.gated_delta_net_convolution(
        normalized, F.tensors.permute(history, axes=(1, 0)),
        F.tensors.reshape(w("conv1d"), (config.hc_width, 1, config.ple_conv_kernel_size)),
        conv_kernel_size=config.ple_conv_kernel_size, dilation=config.ngram_size, round_products=False,
        accumulation_order="chronological", name=f"{prefix}_short_conv",
    )
    convolved, updated = F.tensors.get_items(convolution, 0, 1, name_prefix=f"{prefix}_conv")
    updated = F.tensors.permute(updated, axes=(1, 0))
    injected = F.math.add(streams, F.math.add(raw, convolved), name=f"{prefix}_injected")
    if kept_rows is not None:
        rows, last = history.type.shape[0].fixed_value, kept_rows.type.shape[0].fixed_value
        kept_rows = F.tensors.slice(kept_rows, starts=(last - rows,), ends=(last,), axes=(0,))
        updated = F.nn.embedding(kept_rows, normalized, name=f"{prefix}_kept_history")
    if not return_steps:
        return injected, updated
    fixed = _fixed_tokens(streams)
    if fixed is None or fixed == 1 or fixed >= PREFILL_MIN_TOKENS:
        return injected, updated, None
    rows = history.type.shape[0].fixed_value
    window = F.tensors.concat(history, normalized, axis=0)
    steps = F.tensors.concat(*(F.tensors.slice(window, starts=(t + 1,), ends=(t + 1 + rows,), axes=(0,))
                               for t in range(fixed - 1)), axis=0, name=f"{prefix}_history_steps")
    return injected, updated, steps


def as_bf16(value):
    return value if value.type.dtype == DType.BFLOAT16 else F.tensors.cast(value, "bfloat16")
