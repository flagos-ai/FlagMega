# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Match scaled SwiGLU and NVFP4 projection or quantization fusions."""

from collections import defaultdict
from dataclasses import replace

from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node, _is_single_owner_float
from flagmega.ir import DType, Node, TensorType, logical_type
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.fusion.model import Fusion
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.types.axis import normalize_axis


def _rounds_to_bf16(node):
    post = node.attrs.get("post_ops", ())
    if node.attrs.get("pre_ops") or len(post) != 1 or not isinstance(post[0], Fusion):
        return False
    fusion, = post
    if len(fusion.nodes) != 2:
        return False
    param, cast = fusion.nodes
    return (cast.op == "tensors.cast" and cast.inputs == (param.id,) and fusion.output == cast.id
            and logical_type(cast.type).dtype == DType.BFLOAT16)


def scaled_swiglu_inputs(source, node_map, uses, protected):
    if uses[source.id] != 2 or logical_type(source.type).dtype != DType.BFLOAT16:
        return None
    if source.op == "tensors.cast" and not has_ops(source.attrs):
        mul = node_map[source.inputs[0]]
        if mul.op != "math.mul" or uses[mul.id] != 1 or has_ops(mul.attrs):
            return None
        body = (mul, source)
    elif source.op == "math.mul" and _rounds_to_bf16(source):
        mul, body = source, (source,)
    else:
        return None
    value, expanded = (node_map[key] for key in mul.inputs)
    if value.op == "tensors.broadcast_to":
        value, expanded = expanded, value
    if expanded.op != "tensors.broadcast_to" or uses[expanded.id] != 1 or has_ops(expanded.attrs):
        return None
    scale = node_map[expanded.inputs[0]]
    vtype, stype = logical_type(value.type), logical_type(scale.type)
    if vtype.dtype != DType.FLOAT32 or stype.dtype != DType.FLOAT32 or stype.shape != vtype.shape[-1:]:
        return None
    nodes = (expanded, *body)
    if any(node.id in protected for node in nodes):
        return None
    return (value, scale), nodes, "scaled_swiglu"


def _other_input(node, value):
    lhs, rhs = node.inputs
    return rhs if lhs == value else lhs


def match_nvfp4_row_scale_residual(mm, nmap, users, protected):
    mul, = users[mm.id]
    value_type = logical_type(mm.type)
    if (
        mul.op != "math.mul" or len(mul.inputs) != 2 or has_ops(mul.attrs) or mul.id in protected
        or len(users.get(mul.id, ())) != 1 or mul.type != mm.type or value_type.dtype != DType.BFLOAT16
    ):
        return None
    bcast = nmap[_other_input(mul, mm.id)]
    if (
        bcast.op != "tensors.broadcast_to" or len(bcast.inputs) != 1 or mm.id in bcast.inputs
        or bcast.id in protected or len(users[bcast.id]) != 1 or has_ops(bcast.attrs)
        or bcast.type != mm.type
    ):
        return None
    row_scale = nmap[bcast.inputs[0]]
    scale_type = logical_type(row_scale.type)
    if (
        not isinstance(scale_type, TensorType) or scale_type.rank != 2 or scale_type.dtype != DType.BFLOAT16
        or not _is_single_owner_float(row_scale.type) or scale_type.shape[0] != value_type.shape[0]
        or not scale_type.shape[1].is_fixed or scale_type.shape[1].fixed_value != 1
    ):
        return None
    add, = users[mul.id]
    if add.op != "math.add" or len(add.inputs) != 2 or has_ops(add.attrs) or add.type != mm.type:
        return None
    # Leave an intermediate sum available to matchers for longer residual chains.
    if any(user.op == "math.add" and user.type == add.type for user in users.get(add.id, ())):
        return None
    residual = nmap[_other_input(add, mul.id)]
    if residual.type == mm.type and residual.id not in (mm.id, mul.id, row_scale.id):
        return (row_scale, residual), (bcast, mul, add), (add,), {"row_scale": True, "residual": True}
    return None


def _match_gate(mm, norm, src, nmap, users, positions, protected):
    if (
        mm.op != "math.matmul" or len(mm.inputs) != 2 or mm.inputs[0] != norm.id or has_ops(mm.attrs)
        or mm.attrs.get("transpose_a") or not mm.attrs.get("transpose_b") or mm.id in protected
        or mm.attrs.get("activation_quantization", "none") != "none" or len(users[mm.id]) != 1
    ):
        return None
    weight = nmap[mm.inputs[1]]
    weight_type, src_type = logical_type(weight.type), logical_type(src.type)
    sigmoid, = users[mm.id]
    gate_type = logical_type(sigmoid.type)
    if (
        not isinstance(weight_type, TensorType) or weight_type.rank != 2 or weight_type.dtype != DType.BFLOAT16
        or not weight_type.shape[0].is_fixed or weight_type.shape[0].fixed_value != 1
        or weight_type.shape[1] != src_type.shape[1] or positions[weight.id] >= positions[norm.id]
        or sigmoid.op != "math.sigmoid" or sigmoid.inputs != (mm.id,) or has_ops(sigmoid.attrs)
        or sigmoid.id in protected or not isinstance(gate_type, TensorType) or not _is_single_owner_float(weight.type)
        or sigmoid.type != mm.type or gate_type.dtype != DType.BFLOAT16 or not _is_single_owner_float(sigmoid.type)
    ):
        return None
    return weight, sigmoid


def fuse_rms_norm_nvfp4(nodes, protected, existing_ids, supported_kinds, fresh_id, extract_rms_norm_parts):
    """Keep quantized and gate result IDs stable while removing their private producers."""
    nmap = {node.id: node for node in nodes}
    positions = {node.id: i for i, node in enumerate(nodes)}
    users = defaultdict(list)
    for node in nodes:
        for operand in node.inputs:
            users[operand].append(node)
    replacements, retired = {}, set()
    for quant in nodes:
        hint = quant.attrs.get("schedule_hint") or {}
        if (
            quant.op != "builtin.fused_region" or hint.get("fusion_kind") != "quantize_nvfp4"
            or hint.get("per_tensor_scale") or hint.get("swiglu") or len(quant.inputs) != 1
        ):
            continue
        norm = nmap[quant.inputs[0]]
        if norm.id in protected or norm.id in replacements:
            continue
        if (parts := extract_rms_norm_parts(norm, nmap)) is None:
            continue
        src, gamma, norm_ops, norm_out, norm_hint = parts
        src_type, gamma_type = logical_type(src.type), logical_type(gamma.type)
        if (
            not isinstance(src_type, TensorType) or src_type.rank != 2 or src_type.dtype != DType.BFLOAT16
            or not src_type.shape[1].is_fixed or src_type.shape[1].fixed_value not in (512, 1024, 2048, 4096)
            or not isinstance(gamma_type, TensorType) or gamma_type.dtype not in (DType.FLOAT32, DType.BFLOAT16)
            or gamma_type.shape != src_type.shape[1:] or logical_type(norm.type) != src_type
            or not _is_single_owner_float(src.type) or not _is_single_owner_float(gamma.type)
        ):
            continue
        region = quant.attrs["region"]
        if len(region.nodes) != 2:
            continue
        param, q_body = region.nodes
        if q_body.op != "tensors.quantize" or q_body.inputs != (param.id,) or has_ops(q_body.attrs):
            continue
        q_body = replace(q_body, inputs=(norm_out.id,))
        operands, body, outputs = (src, gamma), (*norm_ops, q_body), (q_body.id,)
        kind, fused_id = "rms_norm_nvfp4", quant.id
        gate = None
        if len(users[norm.id]) == 2 and "rms_norm_gate_nvfp4" in supported_kinds:
            mm = next(user for user in users[norm.id] if user.id != quant.id)
            gate = _match_gate(mm, norm, src, nmap, users, positions, protected)
        if gate is not None:
            weight, sigmoid = gate
            kind, fused_id = "rms_norm_gate_nvfp4", fresh_id(f"{quant.id}_gate", existing_ids)
            operands += (weight,)
            body += (replace(mm, inputs=(norm_out.id, weight.id), metadata={}), replace(sigmoid, metadata={}))
            outputs += (sigmoid.id,)
            retired.update((mm.id, sigmoid.id))
        elif users[norm.id] != [quant] or kind not in supported_kinds:
            continue
        fused = _build_region_node(
            fused_id, operands, body, outputs, pattern="norm_quant",
            schedule_hint={"fusion_kind": kind, "encoding": "nvfp4", **norm_hint}, metadata=quant.metadata,
        )
        gets = () if gate is None else tuple(
            Node(out.id, "builtin.get_item", (fused.id,), out.type, attrs={"index": i}, metadata=out.metadata)
            for i, out in enumerate((quant, sigmoid))
        )
        replacements[norm.id] = (fused, *gets)
        retired.add(quant.id)
    kept = [out for node in nodes if node.id not in retired for out in replacements.get(node.id, (node,))]
    return kept, bool(retired)


def fuse_rms_norm_concat(nodes, hard_protected, existing_ids, supported_kinds, fresh_id, extract_rms_norm_parts,
                         *, module=None):
    """Co-schedule an independent row concat with a cast RMSNorm."""
    if "rms_norm_concat" not in supported_kinds:
        return nodes, False
    nmap = {node.id: node for node in nodes}
    positions = {node.id: i for i, node in enumerate(nodes)}
    norms = defaultdict(list)
    first_use = {}
    scopes = defaultdict(set)
    if module is not None and len(module.functions) > 1:
        for fn in module.functions:
            for member in function_nodes(module, fn):
                scopes[member.id].add(fn.name)
    for i, node in enumerate(nodes):
        for operand in node.inputs:
            first_use.setdefault(operand, i)
    replacements, retired = {}, set()
    for node in nodes:
        if node.id in hard_protected:
            continue
        hint = node.attrs.get("schedule_hint") or {}
        if node.op == "builtin.fused_region" and hint.get("fusion_kind") == "rms_norm_cast":
            src, gamma, *parts = extract_rms_norm_parts(node, nmap)
            src_type, gamma_type = logical_type(src.type), logical_type(gamma.type)
            if (isinstance(src_type, TensorType) and src_type.rank == 2 and src_type.dtype == DType.BFLOAT16
                    and src_type.shape[0].maximum is not None and src_type.shape[1].is_fixed
                    and 0 < src_type.shape[1].fixed_value <= 8192
                    and isinstance(gamma_type, TensorType) and gamma_type.dtype == DType.FLOAT32
                    and gamma_type.shape == src_type.shape[1:]
                    and all(_is_single_owner_float(x.type) for x in (node, src, gamma))):
                norms[src_type].append((node, src, gamma, *parts))
            continue
        if (node.op != "tensors.concat" or has_ops(node.attrs) or not 2 <= len(node.inputs) <= 8
                or not _is_single_owner_float(node.type) or logical_type(node.type).rank != 2
                or normalize_axis(node.attrs["axis"], 2) != 1):
            continue
        taps = tuple(nmap[key] for key in node.inputs)
        tap_type = logical_type(taps[0].type)
        if any(logical_type(tap.type) != tap_type or not _is_single_owner_float(tap.type) for tap in taps):
            continue
        ready = max(positions[tap.id] for tap in taps)
        for norm, src, gamma, norm_ops, norm_out, norm_hint in reversed(norms.get(tap_type, ())):
            if norm.id in retired or norm.id in replacements or scopes.get(norm.id) != scopes.get(node.id):
                continue
            # Placement can introduce tap views after the norm. Move the norm
            # down only when all of its users can still see the same value.
            anchor = norm if positions[norm.id] > ready else node
            if positions[anchor.id] >= first_use.get(norm.id, len(nodes)):
                continue
            outer = tuple(nmap[key] for key in dict.fromkeys((src.id, gamma.id, *node.inputs)))
            indices = {op.id: i for i, op in enumerate(outer)}
            norm_dtype = norm.attrs["schedule_hint"].get("norm_store_dtype", logical_type(norm_out.type).dtype.value)
            fused = _build_region_node(
                fresh_id(f"{norm.id}_pack", existing_ids), outer, (*norm_ops, replace(node, metadata={})),
                (norm_out.id, node.id), pattern="norm_epilogue", metadata=norm.metadata,
                schedule_hint={
                    "fusion_kind": "rms_norm_concat", **norm_hint,
                    "norm_store_dtype": norm_dtype,
                    "tap_operand_indices": tuple(indices[key] for key in node.inputs), "num_taps": len(taps),
                },
            )
            gets = tuple(
                Node(out.id, "builtin.get_item", (fused.id,), out.type, attrs={"index": i}, metadata=out.metadata)
                for i, out in enumerate((norm, node))
            )
            replacements[anchor.id] = (fused, *gets)
            retired.add(node.id if anchor is norm else norm.id)
            break
    kept = [out for node in nodes if node.id not in retired for out in replacements.get(node.id, (node,))]
    return kept, bool(retired)
