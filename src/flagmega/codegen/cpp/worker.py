# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate CPU worker kernels and project thread and buffer metadata."""

from __future__ import annotations

import ast
import os

from flagmega.errors import CodegenError


def _cpu_diagnostic_pools(descriptor) -> dict[str, dict[str, int]]:
    names = tuple(str(value) for value in descriptor.get("signature_arguments", ()))
    result: dict[str, dict[str, int]] = {}
    for pool in descriptor.get("runtime_binding", {}).get("pools", ()):
        name = str(pool["name"])
        if name not in {"workspace", "block_local_data"}:
            continue
        result[name] = {
            "argument_index": names.index(name),
            "nbytes": int(pool["nbytes"]),
        }
    return result


def _validate_cpu_worker_entry(descriptor, stage):
    if tuple(descriptor.get("grid", ())) != (1, 1, 1):
        raise CodegenError(
            "cpu-worker/v1 only supports single-block grid entries.",
            stage=stage,
        )
    events = list(descriptor.get("entry_events", ()))
    for definition in descriptor.get("device_functions", ()):
        events.extend(definition.get("schedule", {}).get("consumer_events", ()))
    unsupported_events = tuple(
        str(event.get("kind")) for event in events
        if event.get("kind") not in {"tir.kernel_call", "function_call", "barrier"}
    )
    if unsupported_events:
        raise CodegenError(
            "cpu-worker/v1 does not support entry event(s) "
            f"{list(dict.fromkeys(unsupported_events))}.",
            stage=stage,
        )
    if any(
        call.get("family") == "paged_attention_partial"
        and call.get("probability_rounding", "normalized") == "normalized"
        and int(call.get("context_shards", 1)) != 1
        for call in descriptor.get("render_calls", ())
    ):
        raise CodegenError(
            "cpu-worker/v1 normalized paged attention requires one context shard.",
            stage=stage,
        )


def _attention_capture_calls(descriptor, event_name):
    events = [
        event for event in descriptor.get("entry_events", ())
        if event.get("kind") == "function_call" and event.get("call") == event_name
    ]
    combines = [
        call for call in descriptor.get("render_calls", ())
        if call.get("family") == "paged_attention_combine" and call.get("variant") == "decode"
    ]
    after_attention = [
        call for call in descriptor.get("render_calls", ())
        if call.get("call") == "decode_layer_after_attention.vectorized.compute"
        and call.get("family") == "elementwise"
        and call.get("variant") == "add"
    ]
    post_norm = [
        call for call in descriptor.get("render_calls", ())
        if call.get("call") == "decode_layer_post_attention_norm.vectorized.compute"
        and call.get("family") == "norm_apply"
    ]
    gate_up = [
        call for call in descriptor.get("render_calls", ())
        if call.get("call") == "decode_layer_mlp_gate_up"
        and call.get("family") == "dense_matmul_glu"
    ]
    return events, combines, after_attention, post_norm, gate_up


def _attention_capture_capacity(combines, stage):
    outputs = combines[0].get("outputs", ())
    buffers = outputs[0].get("buffers", ()) if len(outputs) == 1 else ()
    abi = buffers[0].get("abi", {}) if len(buffers) == 1 else {}
    shape = abi.get("logical_shape", ())
    lanes = abi.get("scalar_lane_count")
    if (
        abi.get("storage_kind") != "canonical_global"
        or len(shape) != 3
        or not isinstance(lanes, int)
        or any(not isinstance(dimension, int) for dimension in shape)
    ):
        raise CodegenError(
            "Attention capture requires a fixed canonical-global output ABI.",
            stage=stage,
        )
    tokens, query_heads, vector_dim = shape
    if (
        query_heads != int(combines[0]["num_query_heads"])
        or vector_dim * lanes != int(combines[0]["head_dim"])
    ):
        raise CodegenError(
            "Attention capture output ABI and call shapes disagree.",
            stage=stage,
        )
    capacity = tokens * query_heads * vector_dim * lanes
    if capacity <= 0:
        raise CodegenError("Attention capture requires a positive output capacity.", stage=stage)
    return capacity


def _attention_capture_gate_capacity(gate_up, post_norm, capacity, stage):
    gate_outputs = gate_up[0].get("outputs", ())
    gate_buffers = gate_outputs[0].get("buffers", ()) if len(gate_outputs) == 1 else ()
    gate_abi = gate_buffers[0].get("abi", {}) if len(gate_buffers) == 1 else {}
    gate_shape = gate_abi.get("logical_shape", ())
    gate_lanes = gate_abi.get("scalar_lane_count")
    if (
        len(gate_shape) != 2 or not isinstance(gate_lanes, int)
        or any(not isinstance(dimension, int) for dimension in gate_shape)
    ):
        raise CodegenError("MLP capture requires a fixed output ABI.", stage=stage)
    gate_up_capacity = gate_shape[0] * gate_shape[1] * gate_lanes
    if gate_up_capacity <= 0 or post_norm[0].get("local_capacity") != capacity:
        raise CodegenError("MLP capture output capacities disagree.", stage=stage)
    return gate_up_capacity


def _attention_capture_diagnostic(descriptor, *, platform, worker_execution, stage):
    layer_env = os.environ.get("FLAGMEGA_CPP_CPU_ATTENTION_DIAGNOSTIC_LAYER")
    if layer_env is None:
        return None
    if platform != "cpu" or worker_execution:
        raise CodegenError(
            "Attention capture requires the CPU emulated-grid backend.",
            stage=stage,
        )
    try:
        layer = int(layer_env)
    except ValueError as error:
        raise CodegenError("Attention capture layer must be an integer.", stage=stage) from error
    event_name = f"layer_{layer}_decode_layer_call"
    events, combines, after_attention, post_norm, gate_up = _attention_capture_calls(descriptor, event_name)
    if (
        layer < 0 or len(events) != 1 or len(combines) != 1
        or len(after_attention) != 1 or len(post_norm) != 1 or len(gate_up) != 1
    ):
        raise CodegenError(
            f"Attention capture cannot uniquely bind layer {layer_env!r}.",
            stage=stage,
        )
    capacity = _attention_capture_capacity(combines, stage)
    gate_up_capacity = _attention_capture_gate_capacity(gate_up, post_norm, capacity, stage)
    return {
        "layer": layer,
        "event": event_name,
        "capacity": capacity,
        "after_attention_call": after_attention[0]["call"],
        "post_norm_call": post_norm[0]["call"],
        "gate_up_call": gate_up[0]["call"],
        "gate_up_capacity": gate_up_capacity,
    }


def _eval_offset_binop(op, left, right):
    if isinstance(op, ast.Add):
        return left + right
    if isinstance(op, ast.Sub):
        return left - right
    if isinstance(op, ast.Mult):
        return left * right
    if isinstance(op, ast.FloorDiv):
        return left // right
    if isinstance(op, ast.Mod):
        return left % right
    if isinstance(op, ast.BitAnd):
        return left and right
    if isinstance(op, ast.BitOr):
        return left or right
    raise ValueError(type(op))


def _eval_offset_compare(op, left, right):
    if isinstance(op, ast.Lt):
        return left < right
    if isinstance(op, ast.LtE):
        return left <= right
    if isinstance(op, ast.Gt):
        return left > right
    if isinstance(op, ast.GtE):
        return left >= right
    raise ValueError(type(op))


def _evaluate_offset_ast(node, env):
    if isinstance(node, ast.Constant) and type(node.value) in (int, bool):
        return int(node.value)
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_evaluate_offset_ast(node.operand, env)
    if isinstance(node, ast.BinOp):
        left = _evaluate_offset_ast(node.left, env)
        right = _evaluate_offset_ast(node.right, env)
        return _eval_offset_binop(node.op, left, right)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left = _evaluate_offset_ast(node.left, env)
        right = _evaluate_offset_ast(node.comparators[0], env)
        return _eval_offset_compare(node.ops[0], left, right)
    raise ValueError(type(node))


class _StripOuterCompare(ast.NodeTransformer):
    def __init__(self, variable):
        self.variable = variable

    def visit_Compare(self, node):
        names = {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}
        if self.variable not in names:
            return ast.copy_location(ast.Constant(True), node)
        if names != {self.variable}:
            raise ValueError("mixed")
        return node


def _contiguous_source_base(offset, predicate, variable, size):
    """Prove a reduction reads one contiguous row; return its base expression.

    The source offset must equal `offset(0) + index` at every index of the
    row. Comparisons in the active predicate that mention the index must hold
    at every index; the ones that depend only on other loop coordinates stay
    in the template as a runtime guard. Mixed terms are not provable.
    """
    import re
    if not isinstance(size, int) or not isinstance(offset, str) or not offset or size < 4:
        return None
    try:
        offset_tree = ast.parse(offset.strip(), mode="eval").body
        if isinstance(predicate, str) and predicate.strip():
            ast.parse(predicate.strip(), mode="eval")
    except SyntaxError:
        return None
    try:
        guard_tree = _StripOuterCompare(variable).visit(
            ast.parse(predicate.strip(), mode="eval").body
            if isinstance(predicate, str) and predicate.strip() else "True")
        env = {name: 1 for name in sorted({child.id for tree in (offset_tree, guard_tree)
                                           for child in ast.walk(tree)
                                           if isinstance(child, ast.Name) and child.id != variable})}
        env[variable] = 0
        origin = _evaluate_offset_ast(offset_tree, env)
        for index in range(size):
            env[variable] = index
            if not _evaluate_offset_ast(guard_tree, env) or _evaluate_offset_ast(offset_tree, env) != origin + index:
                return None
    except (ValueError, ZeroDivisionError, KeyError, TypeError):
        return None
    return re.sub(r"(?<!\w)" + re.escape(variable) + r"(?!\w)", "0", offset)


def _mark_contiguous_norm_sources(descriptor):
    """Let the row statistic read through a pointer when its row is contiguous."""
    for call in descriptor.get("render_calls", ()):
        variable = "norm_reduction_offsets"
        if (call.get("family") == "norm_stats" and call.get("variant") in ("portable", "local")
                and not call.get("use_mean") and "tl.bfloat16" in str(call.get("source", ""))):
            keys = ("source_offset", "source_active", "reduction_capacity")
        elif (call.get("family") == "dense_matmul"
              and call.get("variant") == "packed_k_major_gemv_norm_stats"
              and "tl.bfloat16" in str(call.get("result", ""))):
            keys = ("result_offset", "result_active", "local_n_capacity")
            variable = "dense_local_n_offsets"
        else:
            continue
        offset, predicate, size = (call.get(key) for key in keys)
        if keys[0] == "result_offset" and call.get("result_writer_active"):
            predicate = f"(({predicate}) and ({call['result_writer_active']}))"
        base = _contiguous_source_base(offset, predicate, variable, size)
        if base is not None:
            call["cpp_source_base"] = base
