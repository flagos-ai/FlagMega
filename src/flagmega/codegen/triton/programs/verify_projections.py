# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse projection column copies and eight-row activation preparation."""

from collections import defaultdict
from dataclasses import replace

from flagmega.abi.programs.prefill_projection import hc8_collapse_prefill_tile
from flagmega.codegen.triton.programs.projection.verify_binding import _configure as _configure
from flagmega.codegen.triton.programs.projection.verify_binding import _is_q6_verify as _is_q6_verify
from flagmega.codegen.triton.programs.projection.verify_binding import _parameters as _parameters
from flagmega.codegen.triton.programs.projection.verify_binding import _rows as _rows
from flagmega.codegen.triton.programs.projection.verify_binding import _semantic as _semantic
from flagmega.codegen.triton.programs.projection.verify_prepare import _fuse_prepares as _fuse_prepares
from flagmega.codegen.triton.programs.projection.verify_prepare import _pack_producer as _pack_producer
from flagmega.codegen.triton.programs.projection.verify_prepare import _PrepareFusion as _PrepareFusion
from flagmega.codegen.triton.programs.projection.verify_prepare import _q8_producer as _q8_producer
from flagmega.ir import DistributedType, NoneType, TupleType, ceil_div, tensor_type
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.data_type import DType, VectorType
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


def _hc8_packed_output(producer, source, nodes, users, replacements, width):
    params = _parameters(producer)
    if not params.get("task_mapping") or producer.id + ".packed" in nodes:
        return None
    fields = producer.type.fields if isinstance(producer.type, TupleType) else (producer.type,)
    if isinstance(producer.type, TupleType) and any(
        user is None or user.op != "builtin.get_item" for user in users[producer.id]
    ):
        return None
    source_type = _rows(source.type, verify=False)
    if source_type is None:
        return None
    packed = tensor_type("uint8", (source_type.shape[0], width))
    if isinstance(source.type, DistributedType):
        packed = replace(source.type, tensor=packed)
    index = len(fields)
    # Preserve the field IDs for any callers of the original producer.
    fused_id = producer.id if isinstance(producer.type, TupleType) else producer.id + ".epilogue"
    if fused_id != producer.id and fused_id in nodes:
        return None
    fused = _configure(replace(producer, id=fused_id, type=TupleType((*fields, packed))),
                       hc8_packed_output=index)
    prefix = (fused,)
    if fused_id != producer.id:
        prefix += (make_node("builtin.get_item", producer.id, (fused,), {"index": 0}, producer.metadata),)
    packed_field = make_node("builtin.get_item", producer.id + ".packed", (fused,), {"index": index}, {})
    replacements[producer.id] = (*prefix, packed_field)
    return packed_field


def _use_hc8_inverse_rms(producer, source, projection, nodes, users, replacements):
    """Keep the dense normalized rows in registers once the projection reads packed codes."""
    attrs = producer.attrs["semantic_attrs"]
    streams = nodes[producer.inputs[0]]
    stream_type = getattr(streams.type, "tensor", streams.type)
    if stream_type.dtype != DType.BFLOAT16 or attrs["output_dtype"] != "bfloat16":
        return
    consumers = [user for user in users[source.id] if user is not projection]
    if (len(consumers) != 1 or (collapse := consumers[0]) is None
            or _semantic(collapse) != "nn.hc8_up_collapse" or collapse.inputs[0] != source.id
            or len(collapse.inputs) != 4 or not _parameters(collapse).get("hc8_wide_prefill")):
        return
    has_residual = not isinstance(nodes[producer.inputs[1]].type, NoneType)
    updated_id = producer.id + ".collapse_streams"
    if has_residual and (updated_id in nodes or any(
        user is not source and user.attrs["index"] == 1 for user in users[producer.id]
    )):
        return

    fused, *fields = replacements[producer.id]
    index = int(has_residual)
    inverse_type = tensor_type("float32", (stream_type.shape[0], attrs["hc_count"]))
    if isinstance(source.type, DistributedType):
        inverse_type = replace(source.type, tensor=inverse_type)
    output_types = fused.type.fields
    fused = replace(fused, type=TupleType((*output_types[:index], inverse_type, *output_types[index + 1:])),
                    attrs={**fused.attrs, "semantic_attrs": {**attrs, "emit_inv_rms": True}})
    fused = _configure(fused)
    inverse = make_node("builtin.get_item", source.id, (fused,), {"index": index}, source.metadata)
    if has_residual:
        streams = make_node("builtin.get_item", updated_id, (fused,), {"index": 0}, streams.metadata)
        fields.append(streams)
        replacements[source.id] = (inverse,)
    else:
        fields[0] = inverse
    replacements[producer.id] = (fused, *fields)

    selected, = replacements.get(collapse.id, (collapse,))
    weight = nodes[producer.inputs[2]]
    collapse_attrs = {**selected.attrs["semantic_attrs"], "weight_bias": attrs["weight_bias"]}
    inputs = (streams.id, *selected.inputs[1:], inverse.id, weight.id)
    updated = replace(selected, inputs=inputs, attrs={**selected.attrs, "semantic_attrs": collapse_attrs})
    if distribution := _parameters(selected).get("distribution"):
        types = (streams.type, *distribution["input_types"][1:], inverse.type, weight.type)
        updated = _configure(updated, distribution={**distribution, "input_types": types})
    tokens, packed_width = _rows(source.type, verify=False).shape
    width = packed_width.fixed_value // attrs["hc_count"]
    wide_reconstruction_tile = width == 2048 and _parameters(selected).get("hc8_packed_value_k") == 256
    tile_m, tile_n = (64, 32) if wide_reconstruction_tile else hc8_collapse_prefill_tile(True)
    work = ceil_div(tokens, tile_m) * (-(-width // tile_n))
    recipe = TaskLaunchRecipe(work, 1, "ordinary")
    tuning = {"hc8_wide_reconstruction_tile": True} if wide_reconstruction_tile else {}
    replacements[collapse.id] = (_configure(updated, task_mapping=recipe.to_data(), **tuning),)


def _fuse_hc8_prepares(nodes, users, replacements):
    from flagmega.abi.programs.prefill_projection import hc8_affine_projection

    packed_by_source = {}
    norm_projections = []
    for node in nodes.values():
        params = _parameters(node)
        norm = params.get("variant") == "hc8_mma"
        head = params.get("hc8_wide_prefill") and not params.get("hc8_verify_m8")
        if not (norm or head):
            continue
        slot = 0 if norm else 1
        source = nodes[node.inputs[slot]]
        value = _rows(source.type, verify=False)
        output = _rows(node.type.fields[0] if isinstance(node.type, TupleType) else node.type, verify=False)
        if value is None or output is None:
            continue
        k = value.shape[1].fixed_value
        lanes = output.dtype.lane_count if isinstance(output.dtype, VectorType) else 1
        if ((norm and (value.shape[0].maximum < 256 or not hc8_affine_projection(
                output.shape[1].fixed_value * lanes, k))) or (head and k != 256)):
            continue
        producer = source
        if source.op == "builtin.get_item":
            producer = nodes[source.inputs[0]]
            if source.attrs["index"] != (1 if norm else 0):
                continue
        expected = "nn.hc_pre_norm" if norm else "nn.hc_pre_down_gate"
        if _semantic(producer) != expected or norm and producer.attrs["semantic_attrs"]["hc_count"] != 4:
            continue
        if source.id not in packed_by_source:
            packed_by_source[source.id] = _hc8_packed_output(
                producer, source, nodes, users, replacements, k + (16 if norm else k // 8),
            )
        packed = packed_by_source[source.id]
        if packed is None:
            continue
        inputs = (*node.inputs[:slot], packed.id, *node.inputs[slot + 1:])
        updates = {"hc8_packed_value_k": k}
        if norm:
            unused = {"dense_value"}
            if len(node.inputs) == 4:
                unused.add("dense_weight")
            updates["workspaces"] = tuple(
                workspace for workspace in params["workspaces"] if workspace["name"] not in unused
            )
        if distribution := params.get("distribution"):
            types = distribution["input_types"]
            updates["distribution"] = {**distribution, "input_types": (*types[:slot], packed.type, *types[slot + 1:])}
        replacements[node.id] = (_configure(replace(node, inputs=inputs), **updates),)
        if norm:
            norm_projections.append((producer, source, node))
    for producer, source, projection in norm_projections:
        _use_hc8_inverse_rms(producer, source, projection, nodes, users, replacements)


def _schedule_verify_routing(nodes):
    """Place the pure router and top-k ahead of the shared expert."""
    by_id = {node.id: node for node in nodes}
    order = {node.id: pos for pos, node in enumerate(nodes)}
    before = {}
    moved = set()
    for epilogue in nodes:
        if _semantic(epilogue) != "nn.gated_residual_inject":
            continue
        if len(epilogue.inputs) != 6 or epilogue.attrs["semantic_attrs"].get("gate_reduction") != "precomputed":
            continue
        _, shared_logit, _, down, routed, _ = (by_id[value] for value in epilogue.inputs)
        if _semantic(routed) != "nn.routed_experts_nvfp4_grouped":
            continue
        ids = by_id[routed.inputs[4]]
        if ids.op != "builtin.get_item":
            continue
        route = by_id[ids.inputs[0]]
        if _semantic(route) != "nn.staged_routing":
            continue
        router = by_id[route.inputs[0]]
        if _semantic(router) != "nn.fp32_router_logits":
            continue
        anchor = min((shared_logit.id, down.inputs[0]), key=order.__getitem__)
        pending = [route.id]
        branch = set()
        while pending:
            value = pending.pop()
            if order[value] < order[anchor] or value in branch:
                continue
            node = by_id[value]
            if not node.effect.is_pure or (_semantic(node) or node.op) not in (
                "nn.staged_routing", "nn.fp32_router_logits", "builtin.none", "builtin.const",
                "builtin.const_asset", "tensors.cast", "distributed.sharded_view", "tir.buffer_view",
            ):
                break
            branch.add(value)
            pending.extend(node.inputs)
        else:
            if branch and not branch.intersection(moved):
                before[anchor] = tuple(by_id[value] for value in sorted(branch, key=order.__getitem__))
                moved.update(branch)
    return tuple(item for node in nodes if node.id not in moved for item in (*before.get(node.id, ()), node))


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
        replacements, functions = _fuse_prepares(by_id, users, functions, entry)
    _split_projections(by_id, users, replacements, verify=verify)
    if not verify:
        _fuse_hc8_prepares(by_id, users, replacements)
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
    return (_schedule_verify_routing(lowered) if verify else tuple(lowered)), functions


def fuse_verify_projections(nodes, functions, entry):
    return fuse_projections(nodes, functions, entry, verify=True, hc8_tensor_cores=True)
