# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyTorch reference projection into the representable values of each encoding."""

from dataclasses import dataclass

from flagmega.errors import EvaluationError
from flagmega.ir.types import QuantizedTensorType, quant_encoding

_IQ4_LEVELS = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
_FP4_LEVELS = (0., .5, 1., 1.5, 2., 3., 4., 6.)


@dataclass(frozen=True)
class QuantizedValue:
    """Decoded FP32 values with their encoding and logical storage type."""

    data: object
    type: QuantizedTensorType
    packed: object = None
    scales: object = None
    attrs: object = None

    @property
    def device(self):
        return self.data.device


def dequantized(value):
    return value.data if isinstance(value, QuantizedValue) else value


def reference_quantize(torch, value, result_type):
    encoding = result_type.encoding
    canonical = quant_encoding(encoding.name)
    if any(getattr(encoding, field) != getattr(canonical, field) for field in (
        "scheme", "bits_per_elem", "block_elements", "block_bytes", "group_shape",
        "scale_dtype", "symmetric", "has_zero_point",
    )):
        raise EvaluationError(f"Unsupported reference encoding parameters for {encoding.name!r}.")
    if value.numel() == 0:
        return QuantizedValue(value.float(), result_type)
    if not bool(torch.isfinite(value.float()).all()):
        raise EvaluationError("Reference quantization requires finite input values.")
    shape = tuple(value.shape)
    width = shape[-1] if shape else 1
    block = encoding.block_elements
    padded_width = -(-width // block) * block
    rows = value.float().reshape(-1, width)
    blocks = torch.nn.functional.pad(rows, (0, padded_width - width)).reshape(-1, block)
    project = {
        "q4_0": _signed_linear,
        "q4_1": _affine,
        "q5_0": _signed_linear,
        "q8_0": _q8,
        "q8_1": _q8,
        "int4_gs32": _int4,
        "q4_k": _affine_groups,
        "q5_k": _affine_groups,
        "q6_k": _linear_groups,
        "iq4_nl": _lookup,
        "iq4_xs": _lookup_groups,
        "nvfp4": _nvfp4,
        "block_fp8": _block_fp8,
    }[encoding.name]
    result = project(torch, blocks, encoding.bits_per_elem)
    return QuantizedValue(result.reshape(-1, padded_width)[:, :width].reshape(shape), result_type)


def _nonzero(torch, scale):
    return torch.where(scale == 0, 1.0, scale)


def _signed_linear(torch, blocks, bits):
    limit = 1 << (bits - 1)
    extremum = blocks.gather(-1, blocks.abs().argmax(dim=-1, keepdim=True))
    scale = extremum / -limit
    codes = (blocks / _nonzero(torch, scale) + (limit + 0.5)).floor().clamp(0, 2 * limit - 1) - limit
    return codes * scale.half().float()


def _affine(torch, blocks, bits):
    minimum = blocks.amin(dim=-1, keepdim=True)
    maximum = blocks.amax(dim=-1, keepdim=True)
    limit = (1 << bits) - 1
    scale = (maximum - minimum) / limit
    codes = ((blocks - minimum) / _nonzero(torch, scale) + 0.5).floor().clamp(0, limit)
    return codes * scale.half().float() + minimum.half().float()


def _lookup(torch, blocks, bits):
    extremum = blocks.gather(-1, blocks.abs().argmax(dim=-1, keepdim=True))
    scale = extremum / -127
    units = blocks / _nonzero(torch, scale)
    levels = blocks.new_tensor(_IQ4_LEVELS)
    nearest = (units.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    return levels[nearest] * scale.half().float()


def _q8(torch, blocks, bits):
    scale = blocks.abs().amax(dim=-1, keepdim=True) / 127
    units = blocks / _nonzero(torch, scale)
    codes = units.sign() * (units.abs() + 0.5).floor().clamp_max(127)
    return codes * scale.half().float()


def _int4(torch, blocks, bits):
    scale = (blocks.abs().amax(dim=-1, keepdim=True) / 7).half().float()
    codes = (blocks / _nonzero(torch, scale)).round().clamp(-8, 7)
    return codes * scale


def _unsigned_group_scales(torch, scales):
    step = scales.amax(dim=-2, keepdim=True) / 63
    codes = (scales / _nonzero(torch, step)).round().clamp(0, 63)
    return codes * step.half().float()


def _affine_groups(torch, blocks, bits):
    groups = blocks.reshape(-1, 8, 32)
    max_code = (1 << bits) - 1
    low = groups.amin(dim=-1, keepdim=True).clamp_max(0)
    high = groups.amax(dim=-1, keepdim=True)
    scale = _unsigned_group_scales(torch, (high - low) / max_code)
    offset = _unsigned_group_scales(torch, -low)
    codes = ((groups + offset) / _nonzero(torch, scale)).round().clamp(0, max_code)
    return (codes * scale - offset).reshape_as(blocks)


def _signed_group_scales(torch, scales, limit):
    step = scales.abs().amax(dim=-2, keepdim=True) / (limit - 1)
    codes = (scales / _nonzero(torch, step)).round().clamp(-limit, limit - 1)
    return codes * step.half().float()


def _linear_groups(torch, blocks, bits):
    groups = blocks.reshape(-1, 16, 16)
    peak = groups.gather(-1, groups.abs().argmax(dim=-1, keepdim=True))
    scale = _signed_group_scales(torch, peak / -32, 128)
    codes = (groups / _nonzero(torch, scale)).round().clamp(-32, 31)
    return (codes * scale).reshape_as(blocks)


def _lookup_groups(torch, blocks, bits):
    groups = blocks.reshape(-1, 8, 32)
    peak = groups.gather(-1, groups.abs().argmax(dim=-1, keepdim=True))
    scale = _signed_group_scales(torch, peak / -127, 32)
    units = groups / _nonzero(torch, scale)
    levels = blocks.new_tensor(_IQ4_LEVELS)
    nearest = (units.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    return (levels[nearest] * scale).reshape_as(blocks)


def _nvfp4(torch, blocks, bits):
    scale = (blocks.abs().amax(dim=-1, keepdim=True) / 6).clamp_max(448).to(torch.float8_e4m3fn).float()
    units = blocks / _nonzero(torch, scale)
    absolute = units.abs()
    codes = torch.zeros_like(units, dtype=torch.long)
    for index, boundary in enumerate((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)):
        codes += absolute >= boundary if index % 2 else absolute > boundary
    return blocks.new_tensor(_FP4_LEVELS)[codes] * units.sign() * scale


def _block_fp8(torch, blocks, bits):
    limit = torch.finfo(torch.float8_e4m3fn).max
    scale = blocks.abs().amax(dim=-1, keepdim=True) / limit
    units = (blocks / _nonzero(torch, scale)).clamp(-limit, limit)
    return units.to(torch.float8_e4m3fn).float() * scale


def _unpack_planar_q4_0(torch, rows, width, layout, tile_n):
    n = rows.shape[0]
    groups = width // 32
    flat = rows.contiguous().reshape(-1)
    if layout == "matrix":
        code_bytes = n * groups * 16
        codes = flat[:code_bytes].reshape(n, groups, 16)
        scales = flat[code_bytes:].reshape(n, groups, 2)
    else:
        tiles = n // int(tile_n)
        if layout == "tiled_transposed_f16_codes":
            code_bytes = n * groups * 32
            f16_codes = flat[:code_bytes].view(torch.float16).reshape(tiles, groups, 16, tile_n)
            codes = (f16_codes.float() - 256.0).round().clamp(0, 255).to(torch.uint8)
        else:
            code_bytes = n * groups * 16
            codes = flat[:code_bytes].reshape(tiles, groups, 16, tile_n)
        codes = codes.permute(0, 3, 1, 2).reshape(n, groups, 16)
        scales = flat[code_bytes:].reshape(tiles, groups, tile_n, 2).permute(0, 2, 1, 3).reshape(n, groups, 2)
    return torch.cat((scales, codes), dim=-1).reshape(n, groups * 18).contiguous()


def bind_preencoded(torch, codes, scales, result_type, attrs, *, tensor_scale=None):
    width = attrs["logical_width"]
    native = attrs.get("native_encoding")
    if native is not None:
        from flagmega.ir.formats.quantized import decode_native_rows

        rows = codes.reshape(-1, codes.shape[-1])
        planar_layout = attrs.get("planar_layout")
        if native == "Q4_0" and planar_layout is not None:
            rows = _unpack_planar_q4_0(torch, rows, width, planar_layout, attrs.get("planar_tile_n"))
        decoded = decode_native_rows(rows, native, logical_k=width).reshape(*codes.shape[:-1], width)
    elif result_type.encoding.name == "nvfp4":
        from flagmega.ir.formats.nvfp4 import decode_operands
        from flagmega.ir.formats.weight_storage import NVFP4_GLOBAL_SCALE, unswizzle_block_scale

        batch_shape = codes.shape[:-2]
        n_rows, code_w = codes.shape[-2], codes.shape[-1]
        s_rows, s_cols = scales.shape[-2], scales.shape[-1]
        codes_b = codes.reshape(-1, n_rows, code_w)
        scales_b = scales.reshape(-1, s_rows, s_cols)
        block_rows = int(attrs.get("scale_block_rows", 128))
        decoded_list = []
        for idx in range(codes_b.shape[0]):
            s_mat = scales_b[idx]
            if attrs.get("swizzled_scales"):
                s_mat = unswizzle_block_scale(
                    s_mat.contiguous().view(torch.uint8), n_rows, width // 16, block_rows=block_rows,
                )
            t_scale = NVFP4_GLOBAL_SCALE if tensor_scale is None else (
                tensor_scale if isinstance(tensor_scale, (int, float))
                else tensor_scale.reshape(-1, 1, 1)[idx]
            )
            if "dequant_dtype" in attrs:
                dec = decode_operands(
                    codes_b[idx], s_mat, tensor_scale=t_scale, dtype=getattr(torch, attrs["dequant_dtype"]),
                ).float()
            else:
                dec = decode_operands(codes_b[idx], s_mat)
                dec = dec * (t_scale if isinstance(t_scale, (int, float)) else t_scale.float())
            decoded_list.append(dec)
        decoded = torch.stack(decoded_list, dim=0).reshape(*batch_shape, n_rows, width)
    else:
        block_n, block_k = attrs["scale_block"]
        if codes.dtype == torch.uint8:
            codes = codes.view(torch.int8)
        scale = scales.float().repeat_interleave(block_n, dim=-2).repeat_interleave(block_k, dim=-1)
        decoded = codes.float() * scale[..., :codes.shape[-2], :width]
        if "dequant_dtype" in attrs:
            decoded = decoded.to(getattr(torch, attrs["dequant_dtype"])).float()
    return QuantizedValue(decoded * attrs.get("global_scale", 1.0), result_type, codes, scales, attrs)
