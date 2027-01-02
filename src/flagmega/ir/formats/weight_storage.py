# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Type and verify the storage transforms used in constant weight recipes."""

from collections.abc import Mapping
from dataclasses import replace
from math import isfinite
from struct import pack, unpack

from flagmega.errors import IRSchemaError, IRVerificationError, NumpyMaterializationUnsupported
from flagmega.ir.core.model import DistributedType, DType, TensorType, TupleType, tensor_type
from flagmega.ir.formats.matrix_rows import iq4xs_type, packed_rows_type, requantize_rows
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements
from flagmega.ir.ops.core import (
    get_definition,
)
from flagmega.ir.types.distributed_inference import broadcast_ir_type, broadcast_placement_of, tensor_of

NVFP4_BLOCK_K = 16
NVFP4_GLOBAL_SCALE = 2**-10
Q6_K_ELEMENTS = block_elements("Q6_K")
Q6_K_BYTES = BLOCK_BYTES["Q6_K"]


def nvfp4_weight_types(weight):
    n, k = (dim.fixed_value for dim in weight.shape)
    return tensor_type(DType.UINT8, (n, k // 2)), tensor_type(DType.UINT8, (n, k // NVFP4_BLOCK_K))


def q6_k_weight_type(weight):
    if (not isinstance(weight, TensorType) or weight.rank != 2 or weight.dtype != DType.BFLOAT16
            or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in weight.shape)
            or weight.shape[-1].fixed_value % Q6_K_ELEMENTS):
        raise IRSchemaError("PackQ6KWeight requires a fixed BF16 matrix with complete groups of 256.")
    n, k = (dim.fixed_value for dim in weight.shape)
    return tensor_type(DType.UINT8, (n, k // Q6_K_ELEMENTS * Q6_K_BYTES))


def _int8_options(attributes):
    attrs = dict(attributes)
    block = attrs["block_k"]
    if type(block) is not int or block <= 0 or block & (block - 1):
        raise IRSchemaError("PackInt8Weight block_k must be a positive power of two.")
    if attrs["scale_dtype"] == "float32":
        del attrs["scale_dtype"]
    elif attrs["scale_dtype"] != "float16":
        raise IRSchemaError("PackInt8Weight scale_dtype must be float32 or float16.")
    bit_planes = attrs["bit_planes"]
    if type(bit_planes) is not bool and bit_planes != "dp4a_3_3_2":
        raise IRSchemaError("PackInt8Weight bit_planes must be boolean or 'dp4a_3_3_2'.")
    if not bit_planes:
        del attrs["bit_planes"]
    rounding = attrs["rounding"]
    if rounding == "default":
        del attrs["rounding"]
    elif rounding not in ("hc8", "ggml_q8_0") or block != 32 or attrs.get("scale_dtype") != "float16":
        raise IRSchemaError("Sub-block INT8 rounding ('hc8' or 'ggml_q8_0') requires FP16 K32 scales.")
    return attrs


def _nvfp4_options(attrs):
    result = dict(attrs)
    if result["scale_policy"] == "amax":
        del result["scale_policy"]
    elif result["scale_policy"] != "mse":
        raise IRSchemaError("PackNvfp4Weight scale_policy must be amax or mse.")
    return result


def _fp8_options(attributes):
    attrs = dict(attributes)
    for name in ("block_n", "block_k"):
        value = attrs[name]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise IRSchemaError(f"RequantizeBlockScaledFP8 {name} must be a positive integer.")
    floor = attrs["minimum_amax"]
    try:
        if isinstance(floor, bool) or not isinstance(floor, (int, float)):
            raise TypeError
        floor = unpack("f", pack("f", float(floor)))[0]
        linear_floor = unpack("f", pack("f", floor / 448.))[0]
        if not isfinite(floor) or floor <= 0 or linear_floor <= 0:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as error:
        raise IRSchemaError("RequantizeBlockScaledFP8 minimum_amax must be positive and finite in FP32, "
                            "with a nonzero FP32 scale after division by 448.") from error
    attrs["minimum_amax"] = floor
    if not isinstance(attrs["scale_division"], str) or attrs["scale_division"] not in {"rn", "reciprocal_multiply"}:
        raise IRSchemaError("RequantizeBlockScaledFP8 scale_division must be rn or reciprocal_multiply.")
    return attrs


def _int8_type(weight, attrs):
    if (not isinstance(weight, TensorType) or weight.rank != 2 or weight.dtype != DType.BFLOAT16
            or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in weight.shape)):
        raise IRSchemaError("PackInt8Weight requires a fixed, nonempty rank-two BF16 weight.")
    n, k = (dim.fixed_value for dim in weight.shape)
    block = attrs["block_k"]
    if attrs.get("bit_planes") and (k % 256 or block not in (32, 128) or attrs.get("scale_dtype") != "float16"):
        raise IRSchemaError("INT8 bit planes require complete K256 groups and FP16 K32 or K128 scales.")
    return TupleType((tensor_type(DType.UINT8, (n, k)),
                      tensor_type(attrs.get("scale_dtype", "float32"), (n, -(-k // block)))))


def _nvfp4_type(weight, attrs):
    if (not isinstance(weight, TensorType) or weight.rank != 2 or weight.dtype != DType.BFLOAT16
            or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in weight.shape)
            or weight.shape[-1].fixed_value % NVFP4_BLOCK_K):
        raise IRSchemaError("PackNvfp4Weight requires a fixed BF16 matrix with complete groups of 16.")
    return TupleType(nvfp4_weight_types(weight))


def _q4_0x8_type(weight, attrs):
    if (not isinstance(weight, TensorType) or weight.rank < 2 or weight.dtype != DType.UINT8
            or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in weight.shape)
            or weight.shape[-1].fixed_value % BLOCK_BYTES["Q4_0X8"]):
        raise IRSchemaError("PackQ4_0X8Weight requires fixed Q4_0 rows with complete groups of 256.")
    return weight


def _int8_projection_type(weight, scale, attrs):
    weight, scale = tensor_of(weight), tensor_of(scale)
    if weight.rank != 2 or scale.rank != 2:
        raise IRSchemaError("Four-stream INT8 packing requires rank-two codes and scales.")
    rows, k = weight.shape
    if (weight.dtype != "uint8" or k.value != 8192
            or scale != tensor_type("float16", (rows, 256))):
        raise IRSchemaError("Four-stream INT8 packing requires block-32 weights with FP16 scales.")
    return tensor_type("uint8", (rows, 8208))


def _fp8_type(weight, scale, attrs):
    if isinstance(weight, DistributedType) or isinstance(scale, DistributedType):
        raise IRSchemaError("RequantizeBlockScaledFP8 must run offline before distribution.")
    if weight.dtype != DType.FLOAT8_E4M3FN or scale.dtype != DType.FLOAT32:
        raise IRSchemaError("RequantizeBlockScaledFP8 requires scalar FP8 E4M3FN codes and FP32 scales.")
    if weight.rank < 2 or scale.rank != weight.rank or any(not dim.is_fixed for dim in weight.shape):
        raise IRSchemaError("RequantizeBlockScaledFP8 requires fixed weight/scale shapes of equal rank >=2.")
    bn, bk = attrs["block_n"], attrs["block_k"]
    n, k = (dim.fixed_value for dim in weight.shape[-2:])
    expected = tensor_type(DType.FLOAT32, (*weight.shape[:-2], (n + bn - 1) // bn, (k + bk - 1) // bk))
    if scale != expected:
        raise IRSchemaError(f"RequantizeBlockScaledFP8 scale shape must match {expected}.")
    return TupleType((weight, scale))


def _u8_as_f16_type(source, attrs):
    tensor = tensor_of(source)
    if tensor.dtype != DType.UINT8 or getattr(source, "partial", None) is not None:
        raise IRSchemaError("FP16 byte encoding requires materialized scalar UINT8 values.")
    result = replace(tensor, dtype=DType.FLOAT16)
    return replace(source, tensor=result) if isinstance(source, DistributedType) else result


def _materialize_int8_projection(node, arguments, context):
    codes, scales = arguments
    np = context.numpy
    dequantized = (
        codes.reshape(-1, 4, 64, 32).view(np.int8).astype(np.float32)
        * scales.reshape(-1, 4, 64, 1).astype(np.float32)
    ).reshape(-1, 4, 2048)
    amax = np.abs(dequantized).max(axis=-1)
    scales = np.where(amax > 0, amax / np.float32(127), np.float32(1))
    quantized = np.rint(dequantized / scales[:, :, None]).astype(np.int8)
    return np.concatenate((quantized.reshape(-1, 8192).view(np.uint8), scales.view(np.uint8)), axis=1)


def _materialize_u8_as_f16(node, arguments, context):
    np = context.numpy
    encoded = arguments[0].astype(np.uint16)
    encoded <<= 2
    encoded |= np.uint16(0x5C00)
    return encoded.view(np.float16)


def q4_0_to_planar(value, *, layout="matrix", tile_n=None, fp16_codes=False):
    if layout not in ("matrix", "tiled_k_major"):
        raise IRSchemaError(f"Unsupported q4_0_planar layout {layout!r}.")
    shape = tuple(int(dim) for dim in value.shape)
    block_bytes = BLOCK_BYTES["Q4_0"]
    if len(shape) not in (2, 3) or shape[-1] % block_bytes:
        raise IRSchemaError("q4_0_planar requires rank-2 or rank-3 Q4_0 uint8 weights.")
    batch = shape[:-2]
    rows, row_bytes = shape[-2], shape[-1]
    blocks = row_bytes // block_bytes
    raw = value.reshape((*batch, rows, blocks, block_bytes))
    scales = raw[..., :2]
    codes = raw[..., 2:].reshape((*batch, rows, blocks * 16))
    if layout == "tiled_k_major":
        if type(tile_n) is not int or tile_n <= 0 or rows % tile_n:
            raise IRSchemaError("q4_0_planar tiled_k_major requires tile_n dividing rows.")
        tiles = rows // tile_n
        codes_part = codes.reshape((*batch, tiles, tile_n, blocks * 16)).swapaxes(-2, -1)
        scales_part = scales.reshape((*batch, tiles, tile_n, blocks, 2)).swapaxes(-3, -2)
    else:
        codes_part = codes
        scales_part = scales
    out_block_bytes = 34 if fp16_codes else block_bytes
    out_shape = (*batch, rows, blocks * out_block_bytes)
    scales_flat = scales_part.reshape((*batch, rows * blocks * 2))
    if hasattr(value, "new_empty"):
        import torch

        if fp16_codes:
            encoded = ((codes_part.to(torch.int16) << 2) | 0x5C00).contiguous().view(torch.uint8)
            codes_flat = encoded.reshape((*batch, rows * blocks * 32))
        else:
            codes_flat = codes_part.reshape((*batch, rows * blocks * 16)).contiguous()
        return torch.cat((codes_flat, scales_flat.contiguous()), dim=-1).reshape(out_shape).contiguous()
    import numpy as np

    if fp16_codes:
        encoded = ((np.ascontiguousarray(codes_part).astype(np.uint16) << 2) | np.uint16(0x5C00)).view(np.uint8)
        codes_flat = encoded.reshape((*batch, rows * blocks * 32))
    else:
        codes_flat = np.ascontiguousarray(codes_part.reshape((*batch, rows * blocks * 16)))
    return np.ascontiguousarray(
        np.concatenate((codes_flat, np.ascontiguousarray(scales_flat)), axis=-1).reshape(out_shape)
    )


def _q4_0_planar_options(attrs):
    layout = attrs["layout"]
    tile_n = attrs["tile_n"]
    fp16_codes = attrs["fp16_codes"]
    if type(fp16_codes) is not bool:
        raise IRSchemaError("q4_0_planar fp16_codes must be a boolean.")
    if layout not in ("matrix", "tiled_k_major"):
        raise IRSchemaError(f"Unsupported q4_0_planar layout {layout!r}.")
    if layout == "tiled_k_major":
        if type(tile_n) is not int or tile_n <= 0:
            raise IRSchemaError("q4_0_planar tiled_k_major requires a positive integer tile_n.")
        return {"layout": layout, "tile_n": tile_n, **({"fp16_codes": True} if fp16_codes else {})}
    if tile_n is not None:
        raise IRSchemaError("q4_0_planar matrix layout does not accept tile_n.")
    return {"layout": layout, **({"fp16_codes": True} if fp16_codes else {})}


def _q4_0_planar_type(value, attrs):
    if (
        not isinstance(value, TensorType) or value.dtype != DType.UINT8
        or value.rank not in (2, 3) or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in value.shape)
        or value.shape[-1].fixed_value % BLOCK_BYTES["Q4_0"]
    ):
        raise IRSchemaError("q4_0_planar requires fixed rank-2 or rank-3 Q4_0 uint8 weights.")
    if attrs.get("layout") == "tiled_k_major":
        tile_n = attrs.get("tile_n")
        if value.shape[-2].fixed_value % tile_n:
            raise IRSchemaError("q4_0_planar tiled_k_major requires rows divisible by tile_n.")
    if attrs.get("fp16_codes"):
        blocks = value.shape[-1].fixed_value // BLOCK_BYTES["Q4_0"]
        return tensor_type(DType.UINT8, (*value.shape[:-1], blocks * 34))
    return value


def swap_nibbles(value):
    return (value << 4) | (value >> 4)


def unswizzle_block_scale(value, rows, groups, block_rows=128):
    if block_rows not in (32, 64, 128):
        raise IRSchemaError(f"Unsupported block_rows={block_rows!r}; expected 32, 64, or 128.")
    stripes = block_rows // 32
    padded_rows, padded_groups = value.shape
    return (
        value.reshape(padded_rows // block_rows, padded_groups // 4, 32, stripes, 4)
        .swapaxes(2, 3)
        .reshape(padded_rows // block_rows, padded_groups // 4, block_rows, 4)
        .swapaxes(1, 2)
        .reshape(padded_rows, padded_groups)
    )[:rows, :groups]


def swizzle_block_scale(value, rows, groups, block_rows=128):
    if block_rows not in (32, 64, 128):
        raise IRSchemaError(f"Unsupported block_rows={block_rows!r}; expected 32, 64, or 128.")
    stripes = block_rows // 32
    padded_rows = (rows + block_rows - 1) // block_rows * block_rows
    padded_groups = (groups + 3) // 4 * 4
    if value.shape != (padded_rows, padded_groups):
        if hasattr(value, "new_zeros"):
            padded = value.new_zeros((padded_rows, padded_groups))
        else:
            import numpy as np

            padded = np.zeros((padded_rows, padded_groups), dtype=value.dtype)
        padded[:rows, :groups] = value[:rows, :groups]
    else:
        padded = value
    return (
        padded.reshape(padded_rows // block_rows, stripes, 32, padded_groups // 4, 4)
        .swapaxes(1, 3)
        .reshape(padded_rows, padded_groups)
    )


def _swap_nibbles_type(value, attrs):
    if not isinstance(value, TensorType) or value.dtype != DType.UINT8:
        raise IRSchemaError("Expected a uint8 tensor of packed nibbles.")
    return tensor_type(DType.UINT8, value.shape)


def _unswizzle_block_scale_type(value, attrs):
    rows, groups = attrs["rows"], attrs["groups"]
    block_rows = attrs.get("block_rows", 128)
    if any(type(extent) is not int or extent <= 0 for extent in (rows, groups)):
        raise IRSchemaError("Expected positive logical block-scale extents.")
    if type(block_rows) is not int or block_rows not in (32, 64, 128):
        raise IRSchemaError("Expected block_rows in (32, 64, 128).")
    padded = ((rows + block_rows - 1) // block_rows * block_rows, (groups + 3) // 4 * 4)
    if (not isinstance(value, TensorType) or value.dtype not in (DType.UINT8, DType.FLOAT8_E4M3FN)
            or value.rank != 2 or any(not dim.is_fixed for dim in value.shape)
            or tuple(dim.fixed_value for dim in value.shape) != padded):
        raise IRSchemaError(f"Expected uint8 or E4M3 block scales with padded shape {padded}.")
    return tensor_type(DType.UINT8, (rows, groups))


def _swizzle_block_scale_type(value, attrs):
    rows, groups = attrs["rows"], attrs["groups"]
    block_rows = attrs.get("block_rows", 128)
    if any(type(extent) is not int or extent <= 0 for extent in (rows, groups)):
        raise IRSchemaError("Expected positive logical block-scale extents.")
    if type(block_rows) is not int or block_rows not in (32, 64, 128):
        raise IRSchemaError("Expected block_rows in (32, 64, 128).")
    if (not isinstance(value, TensorType) or value.dtype not in (DType.UINT8, DType.FLOAT8_E4M3FN)
            or value.rank != 2 or any(not dim.is_fixed for dim in value.shape)
            or tuple(dim.fixed_value for dim in value.shape) != (rows, groups)):
        raise IRSchemaError(f"Expected uint8 or E4M3 block scales with shape {(rows, groups)}.")
    padded = ((rows + block_rows - 1) // block_rows * block_rows, (groups + 3) // 4 * 4)
    return tensor_type(DType.UINT8, padded)


def _q6_k_type(weight, attrs):
    return q6_k_weight_type(weight)


def _dequantize_nvfp4_type(weight, scale, global_scale, attrs):
    if weight.dtype != DType.UINT8 or weight.rank != 2 or not all(dim.is_fixed for dim in weight.shape):
        raise IRSchemaError("NVFP4 decoding requires a fixed matrix of packed UINT8 weights.")
    rows, byte_width = (dim.fixed_value for dim in weight.shape)
    groups = byte_width // 8
    shape = ((rows + 127) // 128 * 128, (groups + 3) // 4 * 4) if attrs["swizzled"] else (rows, groups)
    if byte_width % 8 or scale.shape != tensor_type(scale.dtype, shape).shape:
        raise IRSchemaError("NVFP4 block scales do not match the packed weight.")
    if global_scale.rank > 1 or global_scale.rank == 1 and global_scale.shape[0].fixed_value != 1:
        raise IRSchemaError("NVFP4 tensor scale must contain one value.")
    return tensor_type(attrs["dtype"], (rows, byte_width * 2))


# Each transform has a fixed arity and a closed set of format options.
_TYPES = {
    "int8": (1, _int8_type),
    "nvfp4": (1, _nvfp4_type),
    "q4_0x8": (1, _q4_0x8_type),
    "q6_k": (1, _q6_k_type),
    "iq4xs_rows": (1, iq4xs_type),
    "packed_rows": (1, packed_rows_type),
    "int8_projection": (2, _int8_projection_type),
    "fp8_pow2": (2, _fp8_type),
    "swap_nibbles": (1, _swap_nibbles_type),
    "dequantize_nvfp4": (3, _dequantize_nvfp4_type),
    "unswizzle_block_scale": (1, _unswizzle_block_scale_type),
    "swizzle_block_scale": (1, _swizzle_block_scale_type),
    "u8_as_f16": (1, _u8_as_f16_type),
    "q4_0_planar": (1, _q4_0_planar_type),
}
_OPTIONS = {
    "iq4xs_rows": ({"encoding"}, {"first_row": 0, "rows": None}, dict),
    "packed_rows": ({"row_indices"}, {}, dict),
    "int8": ({"block_k"}, {"scale_dtype": "float32", "bit_planes": False, "rounding": "default"}, _int8_options),
    "nvfp4": (set(), {"scale_policy": "amax"}, _nvfp4_options),
    "fp8_pow2": ({"block_n", "block_k"}, {"minimum_amax": 1e-4, "scale_division": "rn"}, _fp8_options),
    "unswizzle_block_scale": ({"rows", "groups"}, {"block_rows": 128}, dict),
    "swizzle_block_scale": ({"rows", "groups"}, {"block_rows": 128}, dict),
    "dequantize_nvfp4": ({"dtype"}, {"swizzled": False}, dict),
    "q4_0_planar": (set(), {"layout": "matrix", "tile_n": None, "fp16_codes": False}, _q4_0_planar_options),
}
_DIRECT_WEIGHTS = frozenset({"int8", "nvfp4", "q4_0x8"})
_BROADCAST_TRANSFORMS = frozenset({
    "iq4xs_rows", "packed_rows", "int8_projection", "swap_nibbles",
    "unswizzle_block_scale", "swizzle_block_scale", "dequantize_nvfp4", "q4_0_planar",
})


def normalize_weight_storage(attributes):
    name, options = attributes["transform"], attributes.get("options")
    if not isinstance(name, str) or name not in _TYPES:
        raise IRSchemaError(f"Unknown weight storage transform {name!r}.")
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise IRSchemaError("Weight storage transform options must be a mapping.")
    required, defaults, normalize = _OPTIONS.get(name, (set(), {}, dict))
    if not required <= options.keys() or options.keys() - required - defaults.keys():
        raise IRSchemaError(f"Invalid {name} weight storage transform options {list(options)!r}.")
    normalized = normalize(defaults | dict(options))
    if name == "fp8_pow2" and normalized["scale_division"] == "rn":
        del normalized["scale_division"]
    return {"transform": name, **({"options": normalized} if normalized else {})}

def weight_storage_type(inputs, attrs):
    name = attrs["transform"]
    arity, infer = _TYPES[name]
    if len(inputs) != arity:
        raise IRSchemaError(f"Weight storage transform {name!r} requires {arity} operands.")
    types = tuple(node.type for node in inputs)
    options = attrs.get("options", {})
    if name in _BROADCAST_TRANSFORMS and (placement := broadcast_placement_of(*types)) is not None:
        logical = infer(*(tensor_of(value) for value in types), options)
        return broadcast_ir_type(logical, placement)
    return infer(*types, options)

def verify_weight_storage(node, module):
    transform = node.attrs["transform"]
    if transform in _DIRECT_WEIGHTS:
        source = module.node_map[node.inputs[0]]
        if not get_definition(source.op).constant_source or source.inputs or not source.effect.is_pure:
            raise IRVerificationError(f"Storage transform {transform!r} requires a constant weight source.",
                                      node_id=node.id)
    elif transform in ("q6_k", "fp8_pow2"):
        label = "PackQ6KWeight" if transform == "q6_k" else "RequantizeBlockScaledFP8"
        _verify_closed_inputs(node, module, label)

def _verify_closed_inputs(node, module, label):
    if any(isinstance(module.node_map[key].type, DistributedType) for key in node.inputs):
        raise IRVerificationError(f"{label} must run offline before distribution.", node_id=node.id)
    # Follow only these inputs' ancestors, even in a large checkpoint.
    pending, seen = list(node.inputs), set()
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        source = module.node_map[key]
        definition = get_definition(source.op)
        closed_leaf = definition.constant_source and not source.inputs
        closed_expression = definition.const_evaluable and definition.deterministic and bool(source.inputs)
        if not source.effect.is_pure or not (closed_leaf or closed_expression):
            raise IRVerificationError(f"{label} requires closed constant inputs; "
                                      "runtime quantization is not supported.", node_id=node.id)
        pending.extend(source.inputs)

def materialize_weight_storage(node, arguments, context):
    name = node.attrs["transform"]
    if name == "iq4xs_rows":
        return requantize_rows(arguments[0], **node.attrs["options"])
    if name == "packed_rows":
        return arguments[0][list(node.attrs["options"]["row_indices"])]
    if name == "int8_projection":
        return _materialize_int8_projection(node, arguments, context)
    if name == "u8_as_f16":
        return _materialize_u8_as_f16(node, arguments, context)
    if name == "swap_nibbles":
        return swap_nibbles(arguments[0])
    if name == "unswizzle_block_scale":
        return context.as_contiguous(unswizzle_block_scale(arguments[0], **node.attrs["options"]))
    if name == "swizzle_block_scale":
        return context.as_contiguous(swizzle_block_scale(arguments[0], **node.attrs["options"]))
    if name == "q4_0_planar":
        return context.as_contiguous(q4_0_to_planar(arguments[0], **node.attrs.get("options", {})))
    raise NumpyMaterializationUnsupported(f"Weight storage transform {name!r} requires the numerical evaluator.")
