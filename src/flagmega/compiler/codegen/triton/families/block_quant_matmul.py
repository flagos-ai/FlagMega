# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Orthogonal block-quantized matrix multiplication parameters."""

from dataclasses import dataclass, replace
from typing import Literal

from flagmega.compiler.codegen.triton.formats import BlockFormatTrait
from flagmega.compiler.codegen.triton.layout.operand_bindings import _pointer, _static_shape
from flagmega.compiler.codegen.triton.layout.physical_access import emit_active_extent


@dataclass(frozen=True)
class BlockQuantMatmulFamily:
    format_trait: BlockFormatTrait
    arity: int
    q8_source: Literal["inline", "smem_coop", "hoisted_global"]
    transport: Literal["direct", "cp_async", "tma"]
    epilogue: Literal["identity", "silu_mul", "quadrant_gate"]
    tile_n: int
    num_warps: int
    default_maxnreg: int | None

    def build(self, implementation):
        """Attach family metadata while retaining its selected kernel ABI."""
        facts = dict(implementation.facts)
        facts["block_quant_matmul"] = {
            "encoding": self.format_trait.encoding, "arity": self.arity,
            "q8_source": self.q8_source, "transport": self.transport,
            "epilogue": self.epilogue, "tile_n": self.tile_n,
            "num_warps": self.num_warps,
        }
        if self.default_maxnreg is not None:
            facts["default_maxnreg"] = self.default_maxnreg
        return replace(implementation, facts=facts)


def block_quant_matmul_family(format_trait: BlockFormatTrait, arity: int,
                              q8_source: Literal["inline", "smem_coop", "hoisted_global"],
                              transport: Literal["direct", "cp_async", "tma"],
                              epilogue: Literal["identity", "silu_mul", "quadrant_gate"],
                              tile_n: int, num_warps: int,
                              default_maxnreg: int | None = None) -> BlockQuantMatmulFamily:
    if arity not in (1, 2) or tile_n <= 0 or num_warps not in (1, 2, 4, 8, 16, 32):
        raise ValueError("Invalid block matrix multiplication geometry")
    return BlockQuantMatmulFamily(format_trait, arity, q8_source, transport, epilogue,
                                  tile_n, num_warps, default_maxnreg)


def quantize_nvfp4_call(raw):
    source = raw["inputs"][0]["buffers"][0]
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    codes, scales = out_bufs[0], out_bufs[1]
    params = raw["parameters"]
    per_tensor_scale = bool(params.get("per_tensor_scale", False))
    ag_ptr = _pointer(out_bufs[2]) if per_tensor_scale else None
    rows, src_k = _static_shape(source["abi"], "local_capacity_shape")
    sem = raw.get("semantic_attrs", {})
    swiglu = bool(sem.get("swiglu", False))
    k = src_k // 2 if swiglu else src_k
    gate_first = bool(sem.get("gate_first", True))
    rows_per_cta = int(params.get("rows_per_cta", 8))
    groups_per_tile = int(params.get("groups_per_tile", 32))
    groups_k = k // 16
    unmasked = (
        not source["abi"].get("active_shape_data") and rows % rows_per_cta == 0 and groups_k % groups_per_tile == 0
    )
    return {
        "k": k, "swiglu": swiglu, "per_tensor_scale": per_tensor_scale, "ag_ptr": ag_ptr,
        "gate_pair_offset": 0 if gate_first else k // 2, "up_pair_offset": k // 2 if gate_first else 0,
        "rows_per_cta": rows_per_cta, "groups_per_tile": groups_per_tile,
        "tiles_k": -(-groups_k // groups_per_tile), "unmasked": unmasked,
        "tokens": emit_active_extent(source["abi"], 0),
        "source_ptr": _pointer(source), "source_row_stride": source["abi"]["scalar_storage_strides"][0],
        "codes_ptr": _pointer(codes), "scales_ptr": _pointer(scales),
    }


def quantize_q8_1_call(raw):
    params = raw["parameters"]
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    packed, scales = out_bufs[0], out_bufs[1]
    scheme = params.get("kernel_scheme")
    is_norm = scheme in ("rms_norm_q8", "add_rms_norm_q8")
    source = raw["inputs"][0]["buffers"][0]
    _, k = _static_shape(source["abi"], "local_capacity_shape")
    common = {
        "k": k, "tokens": emit_active_extent(source["abi"], 0),
        "exact_div": bool(params.get("exact_div", False)),
        "source_ptr": _pointer(source), "source_row_stride": source["abi"]["scalar_storage_strides"][0],
        "packed_ptr": f"({_pointer(packed)}).to(tl.pointer_type(tl.uint32))",
        "packed_row_stride": packed["abi"]["scalar_storage_strides"][0] // 4,
        "scales_ptr": _pointer(scales), "scales_row_stride": scales["abi"]["scalar_storage_strides"][0],
    }
    if is_norm:
        sem = raw.get("semantic_attrs", {})
        is_add = scheme == "add_rms_norm_q8"
        extra = {}
        if is_add:
            addend, res = raw["inputs"][1]["buffers"][0], out_bufs[2]
            extra = {
                "addend_ptr": _pointer(addend), "addend_row_stride": addend["abi"]["scalar_storage_strides"][0],
                "res_ptr": _pointer(res), "res_row_stride": res["abi"]["scalar_storage_strides"][0],
            }
        return {
            **common, **extra, "num_warps": int(params.get("compute_num_warps", 8)),
            "weight_ptr": _pointer(raw["inputs"][2 if is_add else 1]["buffers"][0]),
            "epsilon": repr(float(sem.get("epsilon", 0.0))), "weight_bias": repr(float(sem.get("weight_bias", 0.0))),
            "fp32_scale_mul": bool(sem.get("fp32_scale_mul", False)),
        }
    num_warps = int(params.get("compute_num_warps", 4))
    groups_per_cta = 4 * num_warps
    return {
        **common, "num_warps": num_warps, "groups_per_cta": groups_per_cta,
        "tiles_k": -(-(k // 32) // groups_per_cta), "wide_source": source["abi"]["scalar_dtype"] == "float32",
    }
