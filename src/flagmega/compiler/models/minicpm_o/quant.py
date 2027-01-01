# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind native group-16 float4 matrices and pack BF16 projections offline."""

import os

from flagmega.errors import ImporterError
from flagmega.ir import DType, F, tensor_type
from flagmega.ir.formats.weight_storage import NVFP4_GLOBAL_SCALE

GDN_INPUTS = tuple(f"linear_attn.in_proj_{name}.weight" for name in ("qkv", "z", "b", "a"))
QKVG_INPUTS = tuple(f"self_attn.{part}_proj.weight" for part in ("q", "k", "v"))
SHARED_INPUTS = tuple(f"mlp.shared_expert.{part}_proj.weight" for part in ("gate", "up"))
GDN_FUSED = "linear_attn.in_proj_qkvzba.weight"
QKVG_FUSED = "self_attn.qkvg.weight"
QKVG_SCALE = "self_attn.qkvg_scale"
SHARED_FUSED = "mlp.shared_expert.gate_up_proj.weight"
SHARED_SCALE = "mlp.shared_expert.gate_up_scale"
ATTENTION_PROJECTIONS = frozenset((*QKVG_INPUTS, "self_attn.o_proj.weight"))
LINEAR_ATTENTION_PROJECTIONS = frozenset((GDN_FUSED, "linear_attn.out_proj.weight"))


def attention_q6k_enabled():
    return os.environ.get("FLAGMEGA_MINICPM_ATTN_Q6K", "0") != "0"


def linear_attn_nvfp4_enabled():
    return os.environ.get("FLAGMEGA_MINICPM_LINEAR_ATTN_NVFP4", "1") != "0"


def offline_nvfp4(*weights):
    packed = tuple(F.tensors.get_items(F.tensors.repack(weight, transform="nvfp4"), 0, 1) for weight in weights)
    # Group-16 blocks are row-local. Repacking the raw weights independently
    # lets the compiler fuse the repack with each checkpoint read.
    codes, scales = packed[0] if len(packed) == 1 else (
        F.tensors.concat(*fields, axis=0) for fields in zip(*packed, strict=True)
    )
    scale = F.builtin.splat_const(tensor_type("float32", (1, 1)), NVFP4_GLOBAL_SCALE)
    return codes, scales, scale


def nvfp4_types(shape):
    rows, width = shape
    if width % 16:
        raise ImporterError("MiniCPMO NVFP4 projections require K divisible by 16.")
    return (
        tensor_type("uint8", (rows, width // 2)),
        tensor_type("uint8", (rows, width // 16)),
        tensor_type("float32", (1, 1)),
    )


def bind_nvfp4(graph, stem, shape):
    codes, scales, _ = nvfp4_types(shape)
    scale = graph.checkpoint.tensor_info(stem + "weight_global_scale")
    if scale.dtype != DType.FLOAT32 or scale.shape not in ((), (1,), (1, 1)):
        raise ImporterError(f"MiniCPMO {stem}weight_global_scale must be a float32 scalar.")
    global_scale = graph.bind(stem + "weight_global_scale", scale.storage_type)
    return (
        graph.bind(stem + "weight_packed", codes),
        F.tensors.bitcast(graph.bind(stem + "weight_scale", tensor_type("float8_e4m3fn", scales.shape)), "uint8"),
        global_scale if scale.shape == (1, 1) else F.tensors.reshape(global_scale, (1, 1)),
    )


def reciprocal(value):
    return F.math.div(F.builtin.splat_const(value.type, 1.0), value)


def nvfp4_weight(parts, width):
    return F.tensors.quantize(
        *parts, encoding="nvfp4", logical_dtype="bfloat16", logical_width=width, scale_block=(1, 16),
    )


def q6_k_projection(storage):
    return F.tensors.repack(storage, transform="q6_k", metadata={"gguf_encoding": "Q6_K"})


def dequantize_nvfp4(codes, scales, scale2):
    # The offline decoder takes the high nibble first. The checkpoint and native
    # SM120 paths use the low nibble first. Keep block and tensor scaling in FP32.
    codes = F.tensors.repack(codes, transform="swap_nibbles")
    scales = F.tensors.bitcast(scales, DType.FLOAT8_E4M3FN)
    scale2 = F.tensors.reshape(scale2, (1,))
    dense = F.tensors.repack(codes, scales, scale2, transform="dequantize_nvfp4", options={"dtype": "float32"})
    return F.tensors.cast(dense, DType.BFLOAT16)


def q8_head(source, key, width):
    packed = F.tensors.repack(source, transform="int8", options={
        "block_k": 32, "scale_dtype": "float16", "rounding": "ggml_q8_0", "bit_planes": "dp4a_3_3_2",
    })
    codes = F.tensors.get_item(packed, 0, name=f"{key}.codes", metadata={"bit_planes": "dp4a_3_3_2"})
    scales = F.tensors.get_item(packed, 1, name=f"{key}.scales")
    return F.tensors.quantize(
        codes, scales, encoding="block_fp8", logical_dtype="bfloat16", logical_width=width, scale_block=(1, 32),
        metadata={"bit_planes": "dp4a_3_3_2"},
    )
