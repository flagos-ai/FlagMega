# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Match grouped residual-stream pre-mixing subgraphs."""

from math import prod

from flagmega.ir import DimVar, DType, ExecutionMesh, TensorType, TupleType
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.nn.residual.hc_pre import _HC_COUNT, _HC_PACKED, _HC_RANK
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T, is_transactional_verify
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.rules.neutral.helpers.utility import make_node


def _shape(node):
    if not isinstance(node.type, TensorType):
        return ()
    shape = node.type.shape
    if all(dim.is_fixed for dim in shape):
        return tuple(dim.fixed_value for dim in shape)
    if (isinstance(shape[0], DimVar) and shape[0].minimum is not None and shape[0].minimum >= 1
            and all(dim.is_fixed for dim in shape[1:])):
        return (shape[0], *(dim.fixed_value for dim in shape[1:]))
    return ()


def _f32(node):
    return isinstance(node.type, TensorType) and node.type.dtype == DType.FLOAT32


def _constant(node, nodes):
    if node.op == "tensors.broadcast_to" and not has_ops(node.attrs):
        node = nodes[node.inputs[0]]
    if node.op in {"builtin.scalar_const", "builtin.splat_const"}:
        return node.attrs.get("value")
    return None


def _with_constant(node, nodes, op):
    if node.op == op:
        lhs, rhs = (nodes[value] for value in node.inputs)
        for source, coefficient in ((lhs, rhs), (rhs, lhs)):
            value = _constant(coefficient, nodes)
            if type(value) in (float, int):
                return source, value
    return None


def _without_f32_cast(node, nodes):
    if node.op == "tensors.cast" and _f32(node):
        source = nodes[node.inputs[0]]
        if _f32(source):
            return source
    return node


def _slice_range(node, nodes):
    if node.op != "tensors.slice":
        return None
    source = nodes[node.inputs[0]]
    if len(_shape(source)) != 2:
        return None
    ranges = Slice.ranges(source.type, node.attrs)
    if len(ranges) == 1 and ranges[0][0] == 1 and ranges[0][1].step == 1:
        return ranges[0][1]
    return None


def _normalization(flat, grouped, nodes):
    if flat.op != "tensors.reshape" or not _f32(flat):
        return None
    product = _without_f32_cast(nodes[flat.inputs[0]], nodes)
    if product.id != grouped.id or product.op != "math.mul":
        return None
    norm, affine = (nodes[value] for value in product.inputs)
    if affine.op == "nn.norm_apply":
        norm, affine = affine, norm
    if norm.op != "nn.norm_apply" or not _f32(norm):
        return None
    view, stats, scale, bias = (nodes[value] for value in norm.inputs)
    if (view.op != "tensors.reshape" or not _f32(view) or len(_shape(view)) != 3
            or stats.op != "nn.norm_stats" or stats.inputs != (view.id,)
            or any(op.attrs["axis"] not in (-1, 2) or op.attrs["use_mean"] for op in (norm, stats))
            or norm.attrs.get("input_dtype", "float32") != "float32"
            or norm.attrs.get("round_before_scale", False)
            or norm.attrs.get("compute_profile", "default") != "default"
            or any(key not in ("axis", "use_mean") for key in stats.attrs)
            or _constant(scale, nodes) != 1.0 or _constant(bias, nodes) != 0.0):
        return None
    tokens, count, width = _shape(view)
    streams = nodes[view.inputs[0]]
    if streams.op == "tensors.cast" and not has_ops(streams.attrs):
        source = nodes[streams.inputs[0]]
        if isinstance(source.type, TensorType) and source.type.dtype == DType.BFLOAT16:
            streams = source
    if _shape(streams) != (tokens, count * width) or _shape(flat) != _shape(streams):
        return None
    affine_shape = _shape(view)
    if affine.op == "tensors.broadcast_to":
        if _shape(affine) != affine_shape or has_ops(affine.attrs):
            return None
        affine = nodes[affine.inputs[0]]
        affine_shape = (1, count, width)
    bias_pair = _with_constant(affine, nodes, "math.add")
    weight, bias = bias_pair if bias_pair else (affine, 0.0)
    if weight.op == "tensors.cast" and _f32(weight):
        weight = nodes[weight.inputs[0]]
    if any(not isinstance(dim, int) for dim in affine_shape) or _shape(weight) != affine_shape:
        return None
    elements = prod(affine_shape)
    if weight.op == "tensors.broadcast_to" and _shape(nodes[weight.inputs[0]]) in ((1, count, width), (count, width)):
        weight, elements = nodes[weight.inputs[0]], count * width
    if weight.op == "tensors.reshape":
        weight = nodes[weight.inputs[0]]
    weight_shape = _shape(weight)
    if (not weight_shape or any(not isinstance(dim, int) for dim in weight_shape)
            or prod(weight_shape) != elements
            or weight.type.dtype not in (DType.FLOAT32, DType.BFLOAT16)):
        return None
    return streams, weight, count, norm.attrs["epsilon"], bias


def _projection_operand(projection, nodes):
    """The value a projection multiplies; an FP16-operand projection casts it itself and keeps that cast."""
    value = nodes[projection.inputs[0]]
    if (projection.attrs.get("activation_quantization") == "fp16_operands" and value.op == "tensors.cast"
            and value.type.dtype == DType.FLOAT16):
        return nodes[value.inputs[0]]
    return value


def _match_collapse(anchor, nodes, *, allow_dense_matmul: bool = False):
    if not _f32(anchor):
        return None
    scaled = _with_constant(_without_f32_cast(anchor, nodes), nodes, "math.mul")
    if not scaled:
        return None
    reduction, stream_scale = scaled
    if (reduction.op != "math.reduce_sum" or reduction.attrs["axes"] not in ((1,), (-2,))
            or reduction.attrs["keep_dims"]):
        return None
    product = _without_f32_cast(nodes[reduction.inputs[0]], nodes)
    if product.op != "math.mul" or not _f32(product):
        return None
    left, right = (nodes[value] for value in product.inputs)
    allowed_matmuls = ("math.block_scaled_matmul", "math.matmul") if allow_dense_matmul else (
        "math.block_scaled_matmul",
    )
    for norm, gate in ((left, right), (right, left)):
        if gate.op != "tensors.reshape":
            continue
        sigmoid = nodes[gate.inputs[0]]
        if sigmoid.op != "math.sigmoid":
            continue
        up = nodes[sigmoid.inputs[0]]
        if up.op not in allowed_matmuls or not _f32(up):
            continue
        silu = _projection_operand(up, nodes)
        if silu.op != "math.silu" or not _f32(silu):
            continue
        scaled_down = _with_constant(nodes[silu.inputs[0]], nodes, "math.mul")
        if not scaled_down:
            continue
        start, down_scale = scaled_down
        down = nodes[start.inputs[0]] if start.op == "tensors.slice" else start
        if down.op not in allowed_matmuls or not _f32(down):
            continue
        if len(_shape(down)) != 2 or len(_shape(silu)) != 2:
            continue
        up_rank, rank = _shape(silu)[1], _shape(down)[1]
        if start is not down and _slice_range(start, nodes) != range(up_rank):
            continue
        flat = _projection_operand(down, nodes)
        normalization = _normalization(flat, _without_f32_cast(norm, nodes), nodes)
        if normalization is None or _shape(flat) != _shape(up) or _shape(norm) != _shape(gate):
            continue
        tokens, count, width = _shape(_without_f32_cast(norm, nodes))
        if (_shape(anchor) != (tokens, width) or _shape(down)[0] != tokens or _shape(silu)[0] != tokens
                or _shape(up) != (tokens, count * width)):
            continue
        return flat, down, silu, up, up_rank, rank, down_scale, stream_scale, normalization
    return None


def _injection_outputs(down, up_rank, rank, inject_scale, nodes, uses, returns):
    """Check every consumer of each trailing slice before replacing its output."""
    outputs = []
    for tail in uses[down.id]:
        if _slice_range(tail, nodes) != range(up_rank, rank):
            continue
        if tail.id in returns or not uses[tail.id]:
            return ()
        for scaled in uses[tail.id]:
            if (_with_constant(scaled, nodes, "math.mul") != (tail, inject_scale)
                    or scaled.id in returns or not uses[scaled.id]):
                return ()
            for sigmoid in uses[scaled.id]:
                if sigmoid.op != "math.sigmoid" or sigmoid.id in returns or not uses[sigmoid.id]:
                    return ()
                for output in uses[sigmoid.id]:
                    if _with_constant(output, nodes, "math.mul") != (sigmoid, 2.0):
                        return ()
                    outputs.append(output)
    return outputs


def _match_hc_pre_anchors(
    module, replacements, nodes, fresh, item, updated_from, positions, insert_after, uses, returns, verify_m8,
    *, allow_dense_matmul: bool = False,
):
    sb = module.metadata.get("shape_bucket", {})
    binding = module.metadata.get("shape_bucket_binding", {})
    symbolic_only = (
        str(sb.get("bucket") or "").startswith("prefill")
        or binding.get("is_static_point") is False
    )
    verify = is_transactional_verify(module.metadata)
    for anchor in reversed(module.nodes):
        if (anchor.id in replacements
                or symbolic_only and not any(isinstance(dim, DimVar) for dim in _shape(anchor))):
            continue
        match = _match_collapse(anchor, nodes, allow_dense_matmul=allow_dense_matmul)
        if match is None:
            continue
        flat, down, silu, up, up_rank, rank, down_scale, stream_scale, normalization = match
        if flat.id in replacements or silu.id in replacements:
            continue
        streams, weight, count, epsilon, bias = normalization
        residual = streams.op == "math.add" and all(nodes[i].type == streams.type for i in streams.inputs)
        hyper_inject = (
            (symbolic_only or verify) and streams.op == "nn.hyper_inject"
            and len(streams.inputs) == 3
            and streams.id not in updated_from
            and all(_f32(nodes[i]) for i in streams.inputs[1:])
        )
        round_output = hyper_inject and streams.attrs.get("round_output_bf16", False)
        rounding = {"round_residual_product": True} if (
            hyper_inject and streams.metadata.get("round_residual_product")
        ) else {}
        hc8_down = (
            (symbolic_only or verify) and down.op == "math.block_scaled_matmul"
            and down.attrs.get("weight_encoding") is None
            and down.attrs.get("activation_quantization") == "none"
            and down.attrs.get("weight_block_n") == 1 and down.attrs.get("weight_block_k") == 32
            and not down.attrs.get("paired_swiglu") and not down.attrs.get("int8_plane_screen")
            and not has_ops(down.attrs)
            and nodes[down.inputs[1]].type.dtype == DType.UINT8
            and nodes[down.inputs[2]].type.dtype == DType.FLOAT16
        )
        hc8_up = (
            (symbolic_only or verify) and up.op == "math.block_scaled_matmul"
            and up.attrs.get("weight_encoding") is None
            and up.attrs.get("activation_quantization") == "none"
            and up.attrs.get("weight_block_n") == 1 and up.attrs.get("weight_block_k") == 32
            and not up.attrs.get("paired_swiglu") and not up.attrs.get("int8_plane_screen")
            and not has_ops(up.attrs)
            and up.id not in returns and len(uses[up.id]) == 1
            and up.inputs[0] == silu.id
            and nodes[up.inputs[1]].type.dtype == DType.UINT8
            and nodes[up.inputs[2]].type.dtype == DType.FLOAT16
            and _shape(up)[1] == _shape(flat)[1] and _shape(silu)[1] % 32 == 0
        )
        tap = next((use for use in uses[anchor.id] if use.op == "tensors.cast"
                    and use.metadata.get("speculative_hidden_tap") and use.type.dtype == DType.BFLOAT16), None)
        if (verify_m8 and verify and hc8_down and hc8_up and not residual
                and _f32(streams) and not round_output and _shape(streams)[1:] == (_HC_PACKED,)
                and is_bounded_rows(streams.type.shape[0], max_rows=MAX_SMALL_T) and count == _HC_COUNT
                and up_rank == _HC_RANK and rank in (_HC_RANK, _HC_RANK + _HC_COUNT)
                and down_scale == 0.25 and prod(_shape(weight)) == _HC_PACKED):
            gates = _injection_outputs(down, up_rank, rank, 0.25, nodes, uses, returns) if rank > up_rank else ()
            if all(positions[user.id] > positions[anchor.id] for gate in gates for user in uses[gate.id]):
                none = make_node("builtin.none", fresh(anchor.id + ".none"), (), {}, {})
                base, delta, inject = ((nodes[name] for name in streams.inputs) if hyper_inject
                                       else (streams, none, none))
                mix = make_node(
                    "nn.hc8_pre_mix", fresh(anchor.id + ".hc8"),
                    (base, delta, inject, weight, *(nodes[name] for name in (*down.inputs[1:], *up.inputs[1:]))),
                    {"epsilon": epsilon, "weight_bias": bias, "stream_scale": stream_scale,
                     "capture_tap": tap is not None, **rounding},
                    {**anchor.metadata, "execution_mesh": ExecutionMesh.dynamic().to_data(),
                     "kernel_program_kind": "ordinary"},
                )
                result = ([] if hyper_inject else [none]) + [mix, item(mix, 0, anchor.id, anchor.metadata)]
                index = 1
                if tap is not None:
                    replacements[tap.id] = (item(mix, index, tap.id, tap.metadata),)
                    index += 1
                for gate in gates:
                    result.append(item(mix, index, gate.id, gate.metadata))
                    replacements[gate.id] = ()
                if hyper_inject:
                    updated = item(mix, index + (rank > up_rank), fresh(streams.id + ".updated"), streams.metadata)
                    updated_from[streams.id] = (positions[anchor.id], updated.id)
                    result.append(updated)
                replacements[anchor.id] = tuple(result)
                continue
        attrs = {"hc_count": count, "epsilon": epsilon, "weight_bias": bias, **rounding}
        attrs.update({"round_output_bf16": True} if round_output else {})
        if hc8_down and hc8_up:
            attrs["output_dtype"] = "bfloat16"
        if residual or hyper_inject:
            if hyper_inject:
                base_s, sub_out, inj = (nodes[value] for value in streams.inputs)
                norm_inputs = (base_s, sub_out, weight, inj)
            else:
                norm_inputs = (*(nodes[value] for value in streams.inputs), weight)
            norm = make_node("nn.hc_pre_norm", fresh(flat.id + ".norm"), norm_inputs, attrs, flat.metadata)
            updated = item(norm, 0, fresh(streams.id + ".updated"), streams.metadata)
            actual_flat = item(norm, 1, flat.id, flat.metadata)
            updated_from[streams.id] = (positions[flat.id], updated.id)
            replacements[flat.id] = (norm, updated, actual_flat)
        else:
            none = make_node("builtin.none", fresh(flat.id + ".none"), (), {}, {})
            actual_flat = make_node("nn.hc_pre_norm", flat.id, (streams, none, weight), attrs, flat.metadata)
            replacements[flat.id] = (none, actual_flat)
        if hc8_down and hc8_up:
            down_inputs = (actual_flat, *(nodes[value] for value in down.inputs[1:]))
            down_node = make_node(
                down.op, down.id, down_inputs,
                {**down.attrs, "output_data_type": "float32"}, down.metadata,
            )
            replacements[down.id] = (down_node,)
        else:
            down_node = down

        gate_id = fresh(silu.id + ".gate") if rank > up_rank else silu.id
        inject_scale = down_scale if isinstance(_shape(down)[0], DimVar) else 0.25
        gate = make_node("nn.hc_pre_down_gate", gate_id, (down_node,), {
            "up_rank": up_rank, "down_scale": down_scale, "inject_in_scale": inject_scale,
        }, silu.metadata)
        insert_after[down.id].append(gate)
        replacements[silu.id] = ()
        head_node = gate
        if isinstance(gate.type, TupleType):
            head_node = item(gate, 0, silu.id, silu.metadata)
            insert_after[down.id].append(head_node)
            for output in _injection_outputs(down, up_rank, rank, inject_scale, nodes, uses, returns):
                insert_after[down.id].append(item(gate, 1, output.id, output.metadata))
                replacements[output.id] = ()
        if hc8_up:
            replacements[up.id] = ()
            collapse = make_node(
                "nn.hc8_up_collapse", anchor.id if tap is None else fresh(anchor.id + ".tap"),
                (actual_flat, head_node, nodes[up.inputs[1]], nodes[up.inputs[2]]),
                {"hc_count": count, "stream_scale": stream_scale, "capture_tap": tap is not None}, anchor.metadata,
            )
            if tap is None:
                replacements[anchor.id] = (collapse,)
            else:
                replacements[anchor.id] = (collapse, item(collapse, 0, anchor.id, anchor.metadata))
                replacements[tap.id] = (item(collapse, 1, tap.id, tap.metadata),)
        else:
            replacements[anchor.id] = (make_node("nn.hc_pre_collapse", anchor.id, (actual_flat, up), {
                "hc_count": count, "stream_scale": stream_scale,
            }, anchor.metadata),)
