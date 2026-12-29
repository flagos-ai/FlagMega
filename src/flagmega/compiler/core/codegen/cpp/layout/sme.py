# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve SME staging resources and per-kernel geometry."""

from __future__ import annotations

import ast
from collections.abc import Mapping

from flagmega.abi.native.config import CppCodegenConfig
from flagmega.compiler.core.codegen.cpp.layout.packed import _affine_source_walk


def _apply_sme_call_hints(descriptor, block_threads: int, warp_size: int, config: CppCodegenConfig) -> None:
    for call in descriptor.get("render_calls", ()):
        if call.get("cpp_shard_major_weight") and call.get("variant") == "packed_k_major_gemv_norm_stats":
            groups = call["local_k_capacity"] // call["weight_k_lane"]
            tiles = call["local_n_capacity"] * call["weight_k_lane"] // 512
            concurrency = block_threads // warp_size // tiles
            if groups % (6 * concurrency) == 0:
                call["sme_slots"] = 6
        if call.get("family") == "qkv_parallel_linear":
            outputs = call.get("outputs", ())
            source_walk = _affine_source_walk(call.get("source_offset", ""), "qkv_local_k_offsets")
            if source_walk is not None:
                call["cpp_sme_source_base"], call["cpp_sme_source_stride"] = source_walk
            call["cpp_fused_sme"] = (
                block_threads == 1024 and config.sme_pad == 0
                and call.get("k_lane") == 16
                and call.get("n_lane") == 4
                and [o["local_n_capacity"] for o in outputs] == [128, 64, 64]
                and [o["weight_group_start"] for o in outputs] == [0, 32, 48]
                and call.get("k_predicate_redundant")
                and call.get("local_k_capacity", 0) % 256 == 0
                and call.get("weight_n_group_stride") == 64
                and call.get("weight_k_group_stride") == 4096
                and source_walk is not None and source_walk[1] == 1
                and call.get("weight_owner_stride") == (call.get("local_k_capacity", 0) // 16) * 4096)


def _select_attention_staging(descriptor, capability):
    """Prove the uniform single-query, contiguous GQA-pair staging domain.

    Four head groups share a CTA and its barriers. Pair members cooperate on
    one KV tile, so neither differing query lengths nor a split through a KV
    head's query group is legal. Other domains use the general scalar template.
    """
    if descriptor["block_threads"] != 1024 or descriptor["warp_size"] != 64:
        return

    def affine(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value, {}
        if isinstance(node, ast.Name):
            return 0, {node.id: 1}
        if isinstance(node, ast.BinOp):
            a, av = affine(node.left)
            b, bv = affine(node.right)
            if isinstance(node.op, ast.Add):
                merged = dict(av)
                for key, value in bv.items():
                    merged[key] = merged.get(key, 0) + value
                return a + b, merged
            if isinstance(node.op, ast.Mult) and not (av and bv):
                return a * b, {key: value * b for key, value in av.items()} | {
                    key: value * a for key, value in bv.items()}
        raise ValueError

    for call in descriptor["render_calls"]:
        if call["family"] != "paged_attention_partial":
            continue
        if (call["variant"] != "decode_t16" or call["token_tile"] != 16
                or call["head_dim"] != 128 or call["query_dim_stride"] != call["query_lanes"]
                or call["query_lanes"] % 4 or call["num_query_heads"] != 2 * call["num_kv_heads"]
                or tuple(call["semantic_attrs"]["layout"]) != ("seq", "head", "dim")):
            continue
        inputs = {group["formal"]: group["buffers"] for group in call["inputs"]}
        query = inputs["q"][0]["abi"]
        cache = inputs["state"][0]["abi"]
        state = call["outputs"][0]["buffers"][0]["abi"]
        shape = tuple(state["local_capacity_shape"])
        if (query["scalar_dtype"] != "bfloat16" or query["logical_shape"][0] != 1
                or cache["scalar_dtype"] != "bfloat16" or shape[0] != 1 or shape[2] != 1
                or shape[1] % 4 or call["local_capacity"] != shape[1]):
            continue
        scalar_shape = list(cache["logical_shape"])
        scalar_shape[-1] *= cache["scalar_lane_count"]
        strides, stride = [], 1
        for extent in reversed(scalar_shape):
            strides.append(stride)
            stride *= extent
        # Packed dimension strides count physical vectors; scalar lanes fill
        # the final vector. The other dimensions are scalar storage strides.
        strides[0] = cache["scalar_lane_count"]
        if tuple(reversed(strides)) != tuple(cache["scalar_storage_strides"]):
            continue
        try:
            origin, coefficients = affine(ast.parse(
                state["logical_coordinate_expressions"][1], mode="eval").body)
        except (ValueError, SyntaxError):
            continue
        if (origin % 2 or coefficients.pop("local_coord_1", 0) != 1
                or any(value % 2 for value in coefficients.values())):
            continue
        heads, tile, padding, groups = 4, 64, 32, 8
        shared_bytes = 4 * (heads * (2 * tile + 16 + 2 * groups * 128)) + (
            heads // 2 * 2 * tile * (128 + padding) * 2)
        if shared_bytes > capability.max_shared_memory_bytes:
            continue
        call["cpp_attention_staging"] = {
            "heads": heads, "token_tile": tile, "padding": padding,
            "groups": groups, "gqa": 2, "softmax_tile": 16,
            "value_buffers": 2,
        }
        call["cpp_attention_shared_bytes"] = shared_bytes


def _mark_shared_exit_barriers(descriptor):
    """Merge an exit rendezvous only when every enclosing call reaches one."""
    functions = {f["function"]: f for f in descriptor.get("device_functions", ())}
    schedules = [(None, descriptor["entry_events"]), *(
        (name, f["schedule"]["consumer_events"]) for name, f in functions.items())]

    def follows_barrier(events, index, enclosing, seen=()):
        if index + 1 < len(events):
            return events[index + 1].get("kind") == "barrier"
        if enclosing is None or enclosing in seen:
            return False
        callers = [(owner, events, i) for owner, events in schedules
                   for i, event in enumerate(events)
                   if event.get("kind") == "function_call" and event.get("callee") == enclosing]
        return bool(callers) and all(follows_barrier(events, i, owner, (*seen, enclosing))
                                     for owner, events, i in callers)

    for call in descriptor["render_calls"]:
        if not (call.get("cpp_fused_sme") or (
                call.get("family") == "dense_matmul"
                and call.get("variant") == "packed_k_major_gemv_norm_stats")):
            continue
        uses = [(owner, events, i) for owner, events in schedules
                for i, event in enumerate(events) if event.get("symbol") == call["symbol"]]
        if uses and all(follows_barrier(events, i, owner) for owner, events, i in uses):
            call["cpp_shared_exit_barrier_in_schedule"] = True


def _sme_arena_elems(
    descriptor: Mapping[str, object], warps: int, *, config: CppCodegenConfig | None = None,
) -> int:
    """Elements the shared SME staging arena needs, or 0 if unused.

    Sized for the largest single staging site rather than the sum: the sites
    are separated by schedule barriers, so their live staging data can share
    one allocation. The completed arena is checked against the registered
    target's per-block shared-memory budget.
    """

    config = CppCodegenConfig.from_env_or_defaults() if config is None else config
    if not config.use_sme:
        return 0
    largest = 0
    for call in descriptor.get("render_calls", ()):
        family = call.get("family")
        slots = int(call.get("sme_slots", config.sme_slots))
        if family == "qkv_parallel_linear":
            if call.get("cpp_fused_sme"):
                largest = max(largest, warps * 8 * 512)
            # Q, K and V stage concurrently across K even when the package
            # contains no dense/GLU site to supply an arena on their behalf.
            lane = int(call.get("k_lane") or 0)
            for output in call.get("outputs", ()):
                group = int(output.get("local_n_capacity") or 0) * lane
                if group and group % 512 == 0:
                    tiles = group // 512
                    if tiles < warps and warps % tiles == 0:
                        largest = max(
                            largest, warps * config.sme_slots * (512 + config.sme_pad))
            continue
        if family not in {"dense_matmul", "dense_matmul_glu"}:
            continue
        lane = int(call.get("weight_k_lane") or 0)
        capacity = int(call.get("local_n_capacity") or 0)
        if not lane or not capacity or not call.get("weight_group_stride"):
            continue
        group = capacity * lane
        if group % 512 or (family == "dense_matmul" and group // 512 > warps):
            # Large N may contain complete tiles plus a bounded tail.
            if family == "dense_matmul" and group >= 512:
                largest = max(largest, warps * config.sme_slots * (512 + config.sme_pad))
            continue
        tiles = group // 512
        if tiles > warps:
            continue
        # `config.sme_slots` ring slots per projection the kernel stages.
        projections = 2 if family == "dense_matmul_glu" else 1
        # Dense sites with fewer tiles than warps stage several groups at once
        # so every warp owns a tile and the arena covers all active groups.
        staged = (warps // tiles) * tiles if family == "dense_matmul" and tiles < warps else tiles
        largest = max(
            largest,
            staged * slots * projections * (512 + config.sme_pad))
    return largest
