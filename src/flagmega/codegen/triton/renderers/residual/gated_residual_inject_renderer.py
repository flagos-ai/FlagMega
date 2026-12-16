# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind one replicated gate dot and disjoint stream output tiles."""

from math import ceil

from flagmega.codegen.triton.renderers.common import dense_row_abi
from flagmega.errors import CodegenError


def gated_residual_inject_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _next_power_of_two, _pointer

    names = ("streams", "activation", "gate_weight", "shared_down", "routed_out", "inject_gate")
    inputs = tuple(_buffer(raw, "inputs", name) for name in names)
    routed_abi = inputs[4]["abi"]
    routes, rw = routed_abi["local_capacity_shape"]
    route_fields = {}
    if any(binding["formal"] == "route_scores" for binding in raw["inputs"]):
        scores = _buffer(raw, "inputs", "route_scores")
        if dense_row_abi(scores["abi"], "float32")[1] != routes:
            raise CodegenError("Invalid gated residual route scores.")
        shape = tuple(routed_abi["local_capacity_shape"])
        if (routed_abi["scalar_dtype"] != "float32" or tuple(routed_abi["logical_shape"]) != shape
                or tuple(routed_abi["scalar_storage_strides"]) != (rw, 1)):
            raise CodegenError("Invalid gated residual route parts.")
        route_fields = {"route_scores": _pointer(scores), "routes": routes}
    else:
        dense_row_abi(routed_abi, "float32")
    result = _buffer(raw, "outputs", "result")
    full, k, d, gates, output = (dense_row_abi(binding["abi"], "float32")[1]
                                 for binding in (inputs[0], inputs[1], inputs[3], inputs[5], result))
    weight_abi = inputs[2]["abi"]
    weight_dtype = weight_abi["scalar_dtype"]
    if weight_dtype not in ("float32", "bfloat16"):
        raise CodegenError("Gated residual injection requires FP32 or BF16 gate weights.")
    _, kw = dense_row_abi(weight_abi, weight_dtype)
    params, attrs = raw["parameters"], raw["semantic_attrs"]
    if k != kw or d != rw or output != full or full % d or attrs["inject_offset"] + full // d > gates:
        raise CodegenError("Invalid gated residual injection buffer dimensions.")
    tasks = params["inject_ctas"]
    extent = ceil(full / tasks)
    streams, activation, gate_weight, shared_down, routed_out, _ = inputs
    vector_dot = k % 4 == 0 and all(
        binding["abi"]["alignment_bytes"] % 16 == 0 for binding in (activation, gate_weight)
    )
    vector_output = d % 4 == 0 and extent % 4 == 0 and all(
        binding["abi"]["alignment_bytes"] % 16 == 0
        for binding in (streams, shared_down, routed_out, result)
    )
    return {
        **route_fields,
        **dict(zip((*names, "result"), map(_pointer, (*inputs, result)), strict=True)),
        "k": k, "d": d, "full": full, "chunk": extent, "warps": params["compute_num_warps"],
        "block_k": min(2048, _next_power_of_two(k)), "block_d": min(512, _next_power_of_two(extent)),
        "inject_offset": attrs["inject_offset"], "apply_inject_scale": attrs["apply_inject_scale"],
        "inject_pre_scale": attrs["inject_pre_scale"], "inject_post_scale": attrs["inject_post_scale"],
        "vector_dot": vector_dot, "vector_output": vector_output,
        "round_output_bf16": attrs.get("round_output_bf16", False),
        "task_partition": {"tasks_per_owner": tasks, "disjoint_writes": True, "owner_extent": tasks * extent,
                           "task_extent": extent},
    }
