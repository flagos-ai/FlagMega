# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse projection column copies and eight-row activation preparation."""

from collections import defaultdict
from dataclasses import replace

from flagmega.codegen.triton.programs.projection.verify_binding import _configure as _configure
from flagmega.codegen.triton.programs.projection.verify_binding import _is_q6_verify as _is_q6_verify
from flagmega.codegen.triton.programs.projection.verify_binding import _parameters as _parameters
from flagmega.codegen.triton.programs.projection.verify_binding import _rows as _rows
from flagmega.codegen.triton.programs.projection.verify_binding import _semantic as _semantic
from flagmega.ir import TupleType
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.types.data_type import VectorType
from flagmega.rules.neutral.helpers.utility import make_node


def _column_slices(node, users, total_width, *, verify):
    value = _rows(node.type, verify=verify)
    if value is None or not users[node.id]:
        return None
    scalar = value.dtype.elem_type if isinstance(value.dtype, VectorType) else value.dtype
    lanes = value.dtype.lane_count if isinstance(value.dtype, VectorType) else 1
    copies, views = [], []
    for user in users[node.id]:
        if user is not None and user.op == "tir.buffer_view" and user.attrs.get("alias_kind") == "vector_reinterpret":
            views.append(user)
        else:
            copies.append((value, lanes, user))
    for view in views:
        viewed = _rows(view.type, verify=verify)
        if viewed is None:
            return None
        view_scalar = viewed.dtype.elem_type if isinstance(viewed.dtype, VectorType) else viewed.dtype
        view_lanes = viewed.dtype.lane_count if isinstance(viewed.dtype, VectorType) else 1
        if (view_scalar != scalar or viewed.shape[1].fixed_value * view_lanes != total_width
                or not users[view.id]):
            return None
        copies.extend((viewed, view_lanes, user) for user in users[view.id])
    result = []
    for shape, lane_count, copy in copies:
        if copy is None or _semantic(copy) != "tensors.slice" or not copy.effect.is_pure:
            return None
        attrs = copy.attrs["semantic_attrs"]
        output = _rows(copy.type, verify=verify)
        if (output is None or output.shape[0] != value.shape[0]
                or output.dtype != shape.dtype or has_ops(attrs)):
            return None
        ranges = Slice.ranges(shape, attrs)
        if len(ranges) != 1 or ranges[0][0] != 1 or ranges[0][1].step != 1 or not ranges[0][1]:
            return None
        columns = ranges[0][1]
        result.append((copy, columns.start * lane_count, columns.stop * lane_count))
    return result, views


def _split_projections(nodes, users, replacements, *, verify=True):
    for node in nodes.values():
        params = _parameters(node)
        q6 = _is_q6_verify(node) if verify else (
            params.get("variant") == "prefill_mma" and not params.get("verify_m8")
            and not node.attrs["semantic_attrs"].get("paired_swiglu", False)
        )
        router = (verify and _semantic(node) == "nn.fp32_router_logits"
                  and params.get("variant") in {"mma", "warp_fma"})
        if not (q6 or router) or (value := _rows(node.type, verify=verify)) is None:
            continue
        lanes = value.dtype.lane_count if isinstance(value.dtype, VectorType) else 1
        width = value.shape[1].fixed_value * lanes
        if router and width < 16:
            continue
        match = _column_slices(node, users, width, verify=verify)
        if match is None:
            continue
        copies, views = match
        selected, = replacements.get(node.id, (node,))
        split = _configure(replace(selected, type=TupleType(tuple(copy.type for copy, _, _ in copies))),
                           verify_output_width=width, verify_output_splits=tuple((lo, hi) for _, lo, hi in copies))
        replacements[node.id] = (split,)
        for index, (copy, _, _) in enumerate(copies):
            replacements[copy.id] = (make_node("builtin.get_item", copy.id, (split,), {"index": index}, copy.metadata),)
        for view in views:
            replacements[view.id] = ()


def fuse_projections(nodes, functions, entry, *, verify, hc8_tensor_cores=False):
    by_id = {node.id: node for node in nodes}
    users = defaultdict(list)
    for node in nodes:
        for operand in node.inputs:
            users[operand].append(node)
    for function in functions:
        for output in function.outputs:
            users[output].append(None)
    replacements = {}
    if verify:
        replacements = {}
    _split_projections(by_id, users, replacements, verify=verify)
    lowered = []
    for node in nodes:
        for new in replacements.get(node.id, (node,)):
            params = _parameters(new)
            if params.get("hc8_verify_m8") or params.get("hc8_pre_mix_rows"):
                use_tensor_cores = verify and hc8_tensor_cores
                if "verify_q8_output" in params:
                    packed_mix = params.get("hc8_pre_mix_rows")
                    new = _configure(new, verify_hc8_tile_n=32,
                                     verify_hc8_token_tile=4 if packed_mix and not use_tensor_cores else 8,
                                     **({"verify_hc8_up_tc": True} if use_tensor_cores else {}),
                                     **({"verify_hc8_packed_schedule": True} if packed_mix else {}))
                elif use_tensor_cores:
                    new = _configure(new, verify_hc8_tile_n=32, verify_hc8_up_tc=True)
                else:
                    new = _configure(new, verify_hc8_tile_n=8)
            lowered.append(new)
    return tuple(lowered), functions


def fuse_verify_projections(nodes, functions, entry):
    return fuse_projections(nodes, functions, entry, verify=True, hc8_tensor_cores=True)
