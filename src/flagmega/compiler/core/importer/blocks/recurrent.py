# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Convolution at the input boundary of a recurrent attention block."""

from flagmega.compiler.core.importer.blocks.ffn import scaled_projection
from flagmega.ir import F


def gdn_convolution(qkv, view, weight, *, kernel_size, name, output_view=None):
    operands = (qkv, view, weight) if output_view is None else (qkv, view, weight, output_view)
    return F.nn.gated_delta_net_convolution(*operands, conv_kernel_size=kernel_size, name=name)


def projected_gdn(value, state, qkv_weight, qkv_scale, z_weight, z_scale, b_weight, a_weight,
                  conv_weight, a_log, dt_bias, norm_weight, out_weight, out_scale, *, attrs, name):
    def project(source, weight, scale, role):
        return scaled_projection(
            source, weight, scale, weight_block_n=attrs["weight_block_n"],
            weight_block_k=attrs["weight_block_k"], weight_encoding=attrs.get(f"{role}_weight_encoding"),
            output_data_type=value.type.dtype.value, name=f"{name}_{role}",
        )

    qkv = project(value, qkv_weight, qkv_scale, "qkv")
    z = project(value, z_weight, z_scale, "z")
    conv = gdn_convolution(qkv, state, conv_weight, kernel_size=attrs["conv_kernel_size"], name=f"{name}_conv")
    convolved, state = F.tensors.get_items(conv, 0, 1)
    recurrence_attrs = {key: item for key, item in attrs.items()
                        if key not in {"conv_kernel_size", "weight_block_n", "weight_block_k",
                                       "qkv_weight_encoding", "z_weight_encoding", "output_weight_encoding"}}
    output, state = F.tensors.get_items(gated_delta_net(
        state, convolved, z, value, b_weight, a_weight, a_log, dt_bias, norm_weight,
        **recurrence_attrs, name=name,
    ), 0, 1)
    return project(output, out_weight, out_scale, "output"), state


def gated_delta_net(state, qkv, z, value, beta, decay, a_log, dt_bias, norm_weight, *,
                    state_out=None, name=None, **attrs):
    """Build the recurrence after independently projecting its scalar gates."""
    from flagmega.ir import tensor_type
    from flagmega.ir.formats.quantized import block_elements

    def project(weight, encoding, role):
        if encoding is None:
            typed = F.tensors.cast(weight, value.type.dtype)
            return F.math.matmul(value, typed, transpose_b=True, name=f"{name}_{role}")
        block = block_elements(encoding)
        heads = weight.type.shape[0].fixed_value
        width = value.type.shape[-1].fixed_value
        scales = F.builtin.splat_const(tensor_type("float32", (heads, width // block)), 1.0)
        return scaled_projection(
            value, weight, scales, weight_block_n=1, weight_block_k=block, weight_encoding=encoding,
            activation_quantization=quantization, output_data_type=output_dtype, name=f"{name}_{role}",
        )

    if not attrs.get("preprojected_gates"):
        packed = attrs.pop("packed_projection_q8_1", False)
        quantization = attrs.pop("projection_activation_quantization", None) or (
            "ggml_q8_1_fp32" if packed else "none")
        output_dtype = "float32" if packed else value.type.dtype.value
        beta = project(beta, attrs.pop("b_weight_encoding", None), "beta")
        decay = project(decay, attrs.pop("a_weight_encoding", None), "decay")
        attrs["preprojected_gates"] = True
    return F.nn.gated_delta_net(
        state, qkv, z, value, beta, decay, a_log, dt_bias, norm_weight,
        state_out=state_out, **attrs, name=name,
    )
