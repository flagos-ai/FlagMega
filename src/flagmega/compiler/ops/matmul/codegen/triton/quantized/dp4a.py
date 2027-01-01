# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind DP4A projections to packed activation and weight buffers."""

from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer, _pointer, _static_shape
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent


def encode_prepared_dp4a_call(raw, params, scheme, result, width):
    packed = raw["inputs"][0]["buffers"][0]
    scales = raw["inputs"][0]["buffers"][1]
    _, k = _static_shape(packed["abi"], "local_capacity_shape")
    tile = params.get("dp4a_tile_n", params.get("tile_n", 4))
    num_warps = params.get("dp4a_num_warps", 4)
    base = {
        "width": width, "k": k, "tile": tile, "tiles": width // tile,
        "tokens": emit_active_extent(result["abi"], 0),
        "static_rows": params.get("static_rows"),
        "num_warps": num_warps, "weight_alignment": 8,
        "simt_k128_order": bool(params.get("simt_k128_order", k <= 6144)),
        "packed_ptr": f"({_pointer(packed)}).to(tl.pointer_type(tl.uint32))",
        "packed_row_stride": packed["abi"]["scalar_storage_strides"][0] // 4,
        "scales_ptr": _pointer(scales),
        "scales_row_stride": scales["abi"]["scalar_storage_strides"][0],
        "weight_row_bytes": (k // 256) * 136,
        "output_ptr": _pointer(result),
        "output_row_stride": result["abi"]["scalar_storage_strides"][0],
    }
    if scheme == "dp4a_q8_glu":
        gate_w = raw["inputs"][1]["buffers"][0]
        up_w = raw["inputs"][2]["buffers"][0]
        return {**base, "gate_weight_ptr": _pointer(gate_w), "up_weight_ptr": _pointer(up_w)}
    return {**base, "weight_ptr": _pointer(raw["inputs"][1]["buffers"][0])}


def encode_dp4a_call(raw, params, source, result, width, k):
    codes = _buffer(raw, "inputs", "rhs")
    tile = params.get("dp4a_tile_n", params.get("tile_n", 4))
    num_warps = params.get("dp4a_num_warps", 4)
    default_sched = "pipelined_cs" if (k % 512 == 0 and k <= 6144) else "v3"
    schedule = params.get("dp4a_schedule", default_sched)
    if schedule in ("pipelined_cs", "pipelined_nc") and k % 512 != 0:
        schedule = "v3"
    simt_k128_order = bool(params.get("simt_k128_order", True))
    if schedule in ("pipelined_cs", "pipelined_nc"):
        simt_k128_order = True
    exact_div = bool(params.get("exact_div", True))
    source_row_stride = source["abi"]["scalar_storage_strides"][0]
    weight_alignment = codes["abi"].get("alignment_bytes", 1)
    return {
        "width": width, "k": k, "tile": tile, "tiles": width // tile,
        "tokens": emit_active_extent(result["abi"], 0),
        "num_warps": num_warps, "weight_alignment": 8 if weight_alignment % 8 == 0 else 1,
        "wide_source": (source["abi"]["scalar_dtype"] == "float32"
                        and source["abi"].get("alignment_bytes", 1) % 16 == 0
                        and source_row_stride % 4 == 0),
        "schedule": schedule,
        "simt_k128_order": simt_k128_order,
        "exact_div": exact_div,
        "source_ptr": _pointer(source),
        "source_row_stride": source["abi"]["scalar_storage_strides"][0],
        "weight_ptr": _pointer(codes),
        "weight_row_bytes": (k // 256) * 136,
        "output_ptr": _pointer(result),
        "output_row_stride": result["abi"]["scalar_storage_strides"][0],
    }


def weight_bit_planes(node, context) -> str | None:
    weight = context.module.node_map[node.inputs[1]]
    if bit_planes := weight.metadata.get("bit_planes"):
        return str(bit_planes)
    if not weight.inputs:
        return None
    codes_node = context.module.node_map[weight.inputs[0]]
    bp = codes_node.metadata.get("bit_planes")
    if isinstance(bp, str) and bp:
        return bp
    cur = codes_node
    for _ in range(4):
        if cur.op == "tensors.repack":
            opt_bp = (cur.attrs.get("options") or {}).get("bit_planes")
            return opt_bp if isinstance(opt_bp, str) and opt_bp else None
        if cur.inputs and cur.inputs[0] in context.module.node_map:
            cur = context.module.node_map[cur.inputs[0]]
        else:
            break
    meta = context.module.metadata
    if meta.get("int8_head_bit_planes") == "dp4a_3_3_2":
        head_key = meta.get("dflash_head_key")
        wkey = codes_node.attrs.get("key") or codes_node.metadata.get("weight_key") or codes_node.id or ""
        if head_key and (wkey == f"{head_key}.codes" or wkey.startswith(f"{head_key}.codes.")):
            return "dp4a_3_3_2"
    return None
