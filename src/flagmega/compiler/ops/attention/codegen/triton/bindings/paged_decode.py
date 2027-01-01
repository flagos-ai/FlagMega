# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Paged decode."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _pointer,
    _scalar_expression,
    _static_shape,
    _triton_dtype,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.errors import (
    CodegenError,
)


@register_builtin_family_encoder('paged_attention_split')
def _ordinary_paged_attention_call(raw) -> dict[str, object]:
    query = _buffer(raw, "inputs", "q")
    state = tuple(_buffer(raw, "inputs", "state", index) for index in range(5))
    result = _buffer(raw, "outputs", "result")
    layout = raw["semantic_attrs"]["layout"]
    q_abi, result_abi, cache_abi = query["abi"], result["abi"], state[0]["abi"]
    q_shape = _static_shape(q_abi, "logical_shape")
    cache_shape = _static_shape(cache_abi, "logical_shape")
    if cache_abi["scalar_dtype"] == "uint8":
        raise CodegenError("Ordinary split-KV paged attention does not support int8_g64 KV cache.")
    if cache_shape[2] != 2:
        raise CodegenError("Ordinary split-KV paged attention requires a two-plane KV cache.")
    head_axis, dim_axis = layout.index("head"), layout.index("dim")
    heads = q_shape[head_axis]
    lanes = q_abi.get("scalar_lane_count", 1)
    dim = q_shape[dim_axis] * lanes
    kv_heads = cache_shape[-2]
    if (
        q_shape[layout.index("seq")] != 1
        or heads % kv_heads
        or dim != cache_shape[-1] * cache_abi.get("scalar_lane_count", 1)
        or q_abi["scalar_dtype"] not in ("float16", "bfloat16")
        or result_abi["scalar_dtype"] != q_abi["scalar_dtype"]
        or _static_shape(result_abi, "logical_shape") != q_shape
        or any(_static_shape(abi, "local_capacity_shape") != q_shape for abi in (q_abi, result_abi))
        or raw["semantic_attrs"].get("probability_rounding") != "none"
    ):
        raise CodegenError(
            "Ordinary split-KV requires complete single-token low-precision heads and FP32 probabilities."
        )

    def offset(abi):
        lanes = abi.get("scalar_lane_count", 1)
        coords = {"seq": "0", "head": "_fm_head", "dim": f"(_fm_d // {lanes})"}
        return emit_local_scalar_offset(
            abi, tuple(coords[axis] for axis in layout), lane_coordinate=f"(_fm_d % {lanes})" if lanes != 1 else None,
        )

    scratch = {name: _buffer(raw, "workspaces", name) for name in ("partial_max", "partial_sum", "partial_acc")}
    splits = _static_shape(scratch["partial_max"]["abi"], "logical_shape")[1]
    for name, binding in scratch.items():
        expected = (heads, splits, dim) if name == "partial_acc" else (heads, splits)
        if (_static_shape(binding["abi"], "logical_shape") != expected or binding["abi"]["scalar_dtype"] != "float32"
                or binding["abi"]["memory_sharing_scope"] != "chip"):
            raise CodegenError("Ordinary split-KV requires matching CHIP FP32 partial workspaces.")
    params = raw["parameters"]
    chunks = (dim + params["d_chunk"] - 1) // params["d_chunk"]
    warps = params["num_warps"]
    return {
        "query": _pointer(query), "result": _pointer(result),
        "query_offset": offset(q_abi), "result_offset": offset(result_abi),
        "output_type": _triton_dtype(q_abi["scalar_dtype"]),
        "kv_cache": _pointer(state[0]), "slot_mapping": _pointer(state[3]), "block_table": _pointer(state[4]),
        "layer_id": _scalar_expression(_buffer(raw, "inputs", "layer_id")),
        "num_blocks": cache_shape[0], "num_layers": cache_shape[1], "block_size": cache_shape[3],
        "kv_heads": kv_heads, "heads_per_kv": heads // kv_heads,
        "head_dim": dim, "padded_dim": 1 << (dim - 1).bit_length(),
        "splits": splits, "padded_splits": 1 << (splits - 1).bit_length(),
        "d_chunk": params["d_chunk"], "d_chunks": chunks, "token_tile": params["token_tile"],
        "scale": repr(float(raw["semantic_attrs"]["scale"])),
        **{name: _pointer(binding) for name, binding in scratch.items()},
        "phased_whole_head": True,
        "phase_launches": (("partials", heads * splits, warps), ("core", heads * chunks, warps)),
    }
