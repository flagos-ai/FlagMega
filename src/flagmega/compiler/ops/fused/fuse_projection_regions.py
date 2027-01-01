# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse projection prologues and residual epilogues."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_gated_blocks import _quant_encoding_name
from flagmega.compiler.ops.fused.fuse_structured_regions import (
    _MAX_SINGLE_PASS_NORM_DIM,
    _build_region_node,
    _is_single_owner_float,
    _widened_norm_source,
)
from flagmega.compiler.ops.fused.fuse_swiglu_scale import match_nvfp4_row_scale_residual
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.contracts.schedule_tuning import lookup_schedule_rule
from flagmega.ir import DType, Node, QuantizedTensorType, TensorType, logical_type, make_node
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify


def fuse_q6_split_norms(nodes, protected):
    node_map = {n.id: n for n in nodes}
    uses = Counter(value for n in nodes for value in n.inputs)
    retired = set()
    replacements = {}
    for node in nodes:
        hint = node.attrs.get("schedule_hint") or {}
        if hint.get("fusion_kind") != "q6_k_split":
            continue
        norm_id, weight_id = node.inputs
        if norm_id in protected or uses[norm_id] != 1:
            continue
        norm = node_map[norm_id]
        shape = logical_type(norm.type).shape
        if (shape[0].maximum is None or shape[0].maximum > 16
                or not shape[1].is_fixed or shape[1].fixed_value > 8192):
            continue
        parts = extract_rms_norm_parts(norm, node_map)
        if parts is None:
            continue
        source, gamma, norm_body, norm_output, norm_hint = parts
        if not norm_hint["fp32_scale_mul"] or logical_type(norm.type).dtype != DType.BFLOAT16:
            continue
        outer = (source, node_map[weight_id], gamma)
        if len({operand.id for operand in outer}) != len(outer):
            continue
        region = node.attrs["region"]
        # The RMSNorm body can use its internal output ID instead of its outer ID.
        body = tuple(
            replace(op, inputs=tuple(norm_output.id if value == norm_id else value for value in op.inputs))
            for op in region.nodes[len(region.region.parameters):]
        )
        replacements[node.id] = _build_region_node(
            node.id, outer, (*norm_body, *body), region.region.outputs,
            pattern="matmul_epilogue", schedule_hint={**hint, "norm_prologue": norm_hint},
            metadata=node.metadata,
        )
        retired.add(norm_id)
    return [replacements.get(n.id, n) for n in nodes if n.id not in retired], bool(retired)


@register_fusion_matcher(
    name="FuseQ6KResidual", pattern="matmul_epilogue", root_op="math.add", egraph=False, order=54,
)
def _match_q6_k_residual(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if has_ops(node.attrs) or len(node.inputs) != 2 or not _is_single_owner_float(node.type):
        return None
    for mm_id, residual_id in (node.inputs, node.inputs[::-1]):
        mm, residual = node_map[mm_id], node_map[residual_id]
        if (
            mm.op != "math.matmul" or mm.id in protected or uses[mm.id] != 1 or has_ops(mm.attrs)
            or mm.attrs.get("transpose_a") or not mm.attrs.get("transpose_b")
            or mm.type != residual.type or mm.type != node.type
        ):
            continue
        val, weight = (node_map[i] for i in mm.inputs)
        if (weight.op != "tensors.quantize" or _quant_encoding_name(weight) != "q6_k"
                or len({val.id, weight.id, residual.id}) != 3):
            continue
        source, output = logical_type(val.type), logical_type(node.type)
        if (source.rank != 2 or output.rank != 2 or source.shape[0].maximum is None
                or not source.shape[1].is_fixed
                or not output.shape[1].is_fixed or source.shape[1].fixed_value % 512):
            continue
        fused = _build_region_node(
            node.id, (val, weight, residual),
            (replace(mm, metadata={}), replace(node, metadata={})), (node.id,),
            pattern="matmul_epilogue",
            schedule_hint={"fusion_kind": "q6_k_residual", "weight_encoding": "q6_k"},
            metadata=node.metadata,
        )
        return fused, (mm.id,), (mm, node), "matmul_epilogue", "q6_k_residual"
    return None


def extract_rms_norm_parts(node: Node, nmap: Mapping[str, Node]):
    """Return (src, weight, body_ops, norm_out_node, hint) for nn.rms_norm or rms_norm_cast region."""
    if node.op == "nn.rms_norm" and not has_ops(node.attrs):
        src, weight = nmap[node.inputs[0]], nmap[node.inputs[1]]
        norm_body = replace(node, metadata={})
        hint = {
            "epsilon": float(node.attrs.get("epsilon", 0.0)),
            "weight_bias": float(node.attrs.get("weight_bias", 0.0)),
            "fp32_scale_mul": False,
        }
        return src, weight, (norm_body,), norm_body, hint
    if node.op == "builtin.fused_region":
        hint = node.attrs.get("schedule_hint") or {}
        if hint.get("fusion_kind") == "rms_norm_cast":
            src, weight = nmap[node.inputs[0]], nmap[node.inputs[1]]
            region = node.attrs["region"]
            body_ops = tuple(n for n in region.nodes if n.op != "builtin.var")
            out_node = next(n for n in body_ops if n.id == region.region.outputs[0])
            norm_hint = {
                "epsilon": float(hint.get("epsilon", 0.0)),
                "weight_bias": float(hint.get("weight_bias", 0.0)),
                "fp32_scale_mul": bool(hint.get("fp32_scale_mul", True)),
            }
            return src, weight, body_ops, out_node, norm_hint
    return None


def fuse_router_norms(nodes, protected, existing_ids, fresh_id):
    node_map = {n.id: n for n in nodes}
    pos = {n.id: i for i, n in enumerate(nodes)}
    users = defaultdict(list)
    for node in nodes:
        for operand in node.inputs:
            users[operand].append(node)
    retired, replacements = set(), {}
    for route in nodes:
        if route.op != "nn.moe_route":
            continue
        mm = node_map[route.inputs[0]]
        if (mm.op != "math.matmul" or has_ops(mm.attrs) or mm.id in protected or mm.id in replacements
                or mm.attrs.get("transpose_a") or not mm.attrs.get("transpose_b")
                or not _is_single_owner_float(mm.type) or logical_type(mm.type).dtype != DType.FLOAT32):
            continue
        norm, weight = (node_map[value] for value in mm.inputs)
        if (norm.id in protected or norm.id in retired or logical_type(weight.type).dtype != DType.BFLOAT16
                or logical_type(norm.type).dtype != DType.BFLOAT16
                or any(pos[user.id] < pos[mm.id] for user in users[norm.id])):
            continue
        shape = logical_type(norm.type).shape
        experts = logical_type(mm.type).shape[-1]
        if (len(shape) != 2 or shape[0].maximum is None or shape[0].maximum > 16 or not shape[1].is_fixed
                or not experts.is_fixed or not 32 <= experts.fixed_value <= 1024
                or not 512 <= shape[1].fixed_value <= 4096 or shape[1].fixed_value % 128):
            continue
        parts = extract_rms_norm_parts(norm, node_map)
        if parts is None:
            continue
        source, gamma, norm_body, norm_out, hint = parts
        if not hint["fp32_scale_mul"] or len({source.id, gamma.id, weight.id}) != 3:
            continue
        matmul = replace(mm, inputs=(norm_out.id, weight.id), metadata={})
        fused = _build_region_node(
            fresh_id(f"{mm.id}_norm", existing_ids),
            (source, gamma, weight), (*norm_body, matmul), (norm_out.id, matmul.id),
            pattern="matmul_epilogue", schedule_hint={**hint, "fusion_kind": "norm_router"}, metadata=mm.metadata,
        )
        replacements[mm.id] = (
            fused,
            Node(norm.id, "builtin.get_item", (fused.id,), norm.type, attrs={"index": 0}, metadata=norm.metadata),
            Node(mm.id, "builtin.get_item", (fused.id,), mm.type, attrs={"index": 1}, metadata=mm.metadata),
        )
        retired.add(norm.id)
    return [item for n in nodes if n.id not in retired for item in replacements.get(n.id, (n,))], bool(retired)


@register_fusion_matcher(
    name="FuseLastRowQuantizedMatmul", pattern="matmul_epilogue", root_op="math.matmul", egraph=False, order=55,
)
def _match_last_row_matmul(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if (
        node.op != "math.matmul" or len(node.inputs) != 2 or has_ops(node.attrs)
        or node.attrs.get("transpose_a") or not node.attrs.get("transpose_b")
        or node.attrs.get("activation_quantization", "none") != "none"
        or not _is_single_owner_float(node.type)
    ):
        return None
    row, weight = (node_map[key] for key in node.inputs)
    if (
        row.op != "tensors.slice" or has_ops(row.attrs) or row.id in protected or uses[row.id] != 1
        or tuple(row.attrs["axes"]) != (0,) or tuple(row.attrs["starts"]) != (-1,)
        or tuple(row.attrs["ends"]) != (None,) or tuple(row.attrs.get("steps", (1,))) != (1,)
        or not isinstance(weight.type, QuantizedTensorType) or _quant_encoding_name(weight) != "block_fp8"
        or weight.metadata.get("bit_planes") != "dp4a_3_3_2"
    ):
        return None
    value = node_map[row.inputs[0]]
    source = logical_type(value.type)
    if (
        not _is_single_owner_float(value.type) or source.rank != 2 or source.dtype != DType.FLOAT32
        or (source.shape[0].minimum or 0) < 1 or not source.shape[1].is_fixed
        or source.shape[1].fixed_value % 1024
    ):
        return None
    chain = (row, node)
    fused = _build_region_node(
        node.id, (value, weight), tuple(replace(op, metadata={}) for op in chain), (node.id,),
        pattern="matmul_epilogue", schedule_hint={"fusion_kind": "q8_last_row"}, metadata=node.metadata,
    )
    return fused, (row.id,), chain, "matmul_epilogue", "q8_last_row"


@register_fusion_matcher(name="FuseCastRmsNormCast", pattern="norm_epilogue", root_op="tensors.cast", order=20)
def _match_cast_rms_norm_cast(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if node.op != "tensors.cast" or has_ops(node.attrs) or not _is_single_owner_float(node.type):
        return None
    out_t = logical_type(node.type)
    norm = node_map.get(node.inputs[0])
    output_casts = (node,)
    if out_t.dtype == DType.FLOAT32:
        if (
            norm is None or norm.op != "tensors.cast" or has_ops(norm.attrs)
            or uses[norm.id] != 1 or norm.id in protected
            or logical_type(norm.type).dtype not in (DType.BFLOAT16, DType.FLOAT16)
        ):
            return None
        output_casts = (norm, node)
        norm = node_map.get(norm.inputs[0])
    rounded_type = logical_type(output_casts[0].type)
    if rounded_type.dtype not in (DType.BFLOAT16, DType.FLOAT16):
        return None
    if (
        norm is None or norm.op != "nn.rms_norm" or has_ops(norm.attrs)
        or uses[norm.id] != 1 or norm.id in protected or logical_type(norm.type).dtype != DType.FLOAT32
        or norm.attrs.get("compute_profile")
    ):
        return None
    c_in, w = node_map.get(norm.inputs[0]), node_map.get(norm.inputs[1])
    if c_in is None or w is None or logical_type(w.type).dtype != DType.FLOAT32:
        return None
    if (
        c_in.op == "tensors.cast" and not has_ops(c_in.attrs)
        and uses[c_in.id] == 1 and c_in.id not in protected
    ):
        x = node_map.get(c_in.inputs[0])
        if x is None or x.id == w.id or not _is_single_owner_float(x.type) or logical_type(x.type) != rounded_type:
            return None
        chain_ops = (c_in, norm, *output_casts)
    elif (
        _is_single_owner_float(c_in.type)
        and logical_type(c_in.type).dtype == DType.FLOAT32
        and logical_type(c_in.type).shape == out_t.shape
        and c_in.id != w.id
    ):
        x = c_in
        chain_ops = (norm, *output_casts)
    else:
        return None
    if not out_t.shape or not out_t.shape[-1].is_fixed or out_t.shape[-1].fixed_value > _MAX_SINGLE_PASS_NORM_DIM:
        return None
    fused = _build_region_node(
        node.id, (x, w),
        tuple(replace(op, metadata={}) for op in chain_ops),
        (node.id,),
        pattern="norm_epilogue",
        schedule_hint={
            "fusion_kind": "rms_norm_cast",
            "epsilon": float(norm.attrs.get("epsilon", 0.0)),
            "weight_bias": float(norm.attrs.get("weight_bias", 0.0)),
            "fp32_scale_mul": True,
            "norm_store_dtype": rounded_type.dtype.value,
        },
        metadata=norm.metadata,
    )
    return fused, tuple(op.id for op in chain_ops[:-1]), chain_ops, "norm_epilogue", "rms_norm_cast"


@register_fusion_matcher(name="FuseCastRmsNorm", pattern="norm_epilogue", root_op="nn.rms_norm", order=21)
def _match_cast_rms_norm(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if (
        node.op != "nn.rms_norm" or len(node.inputs) != 2 or has_ops(node.attrs)
        or not _is_single_owner_float(node.type) or node.attrs.get("compute_profile")
    ):
        return None
    cast, weight = (node_map[key] for key in node.inputs)
    source = _widened_norm_source(cast, node_map, uses, protected)
    if source is None or source.id == weight.id:
        return None
    out = logical_type(node.type)
    if not out.shape or not out.shape[-1].is_fixed or out.shape[-1].fixed_value > _MAX_SINGLE_PASS_NORM_DIM:
        return None
    chain = (cast, node)
    fused = _build_region_node(
        node.id, (source, weight), tuple(replace(op, metadata={}) for op in chain), (node.id,),
        pattern="norm_epilogue",
        schedule_hint={
            "fusion_kind": "rms_norm_cast",
            "epsilon": float(node.attrs["epsilon"]),
            "weight_bias": float(node.attrs["weight_bias"]),
            "fp32_scale_mul": True,
        },
        metadata=node.metadata,
    )
    return fused, (cast.id,), chain, "norm_epilogue", "rms_norm_cast"


def _projection_slices(value, users):
    output = logical_type(value.type)
    if not 2 <= len(users) <= 10 or not _is_single_owner_float(value.type):
        return ()
    if output.rank != 2 or not output.shape[1].is_fixed:
        return ()
    slices = []
    for user in users:
        if user.op != "tensors.slice" or user.inputs != (value.id,) or has_ops(user.attrs):
            return ()
        ranges = Slice.ranges(output, user.attrs)
        if len(ranges) != 1 or ranges[0][0] != 1 or ranges[0][1].step != 1:
            return ()
        slices.append((user, ranges[0][1]))
    slices.sort(key=lambda item: item[1].start)
    end = 0
    for _, columns in slices:
        if columns.start != end or len(columns) == 0:
            return ()
        end = columns.stop
    return tuple(slices) if end == output.shape[1].fixed_value else ()


def _is_column_scale_multiply(node):
    if node.attrs.get("pre_ops"):
        return False
    post = node.attrs.get("post_ops", ())
    if not post:
        return logical_type(node.type).dtype == DType.FLOAT32
    if len(post) != 1 or post[0] is None:
        return False
    body = post[0]
    return (
        len(body.nodes) == 2 and body.nodes[1].op == "tensors.cast"
        and body.nodes[1].inputs == (body.parameter.id,) and body.output == body.nodes[1].id
        and not has_ops(body.nodes[1].attrs) and logical_type(body.input_type).dtype == DType.FLOAT32
    )


def _projection_epilogue(mm, nmap, users, protected):
    sinks = users[mm.id]
    if len(sinks) == 1:
        user = sinks[0]
        if user.op in ("math.add", "math.mul") and len(user.inputs) == 2:
            other = nmap[user.inputs[1] if user.inputs[0] == mm.id else user.inputs[0]]
            if (user.op == "math.add" and not has_ops(user.attrs)
                    and other.id != mm.id and mm.type == user.type == other.type):
                return (other,), (user,), (user,), {"residual": True}
            value_type = logical_type(mm.type)
            if (user.op == "math.mul" and other.op == "tensors.broadcast_to" and mm.id not in other.inputs
                    and other.id not in protected and len(users[other.id]) == 1 and not has_ops(other.attrs)
                    and value_type.dtype == DType.FLOAT32 and _is_column_scale_multiply(user)):
                scale = nmap[other.inputs[0]]
                scale_type = logical_type(scale.type)
                if (
                    isinstance(scale_type, TensorType) and scale_type.dtype == DType.FLOAT32
                    and scale_type.shape == value_type.shape[-1:]
                    and (slices := _projection_slices(user, users[user.id])) and user.id not in protected
                ):
                    split_ops = tuple(node for node, _ in slices)
                    return ((scale,), (other, user, *split_ops), split_ops,
                            {"column_scale": True, "split_ends": tuple(r.stop for _, r in slices)})
        if user.op == "math.mul":
            return match_nvfp4_row_scale_residual(mm, nmap, users, protected)
    slices = _projection_slices(mm, sinks)
    if slices:
        ops = tuple(node for node, _ in slices)
        return (), ops, ops, {"split_ends": tuple(r.stop for _, r in slices)}
    return None


def _projection_quantizer(lhs, rule, name, per_tensor, nmap, users, protected):
    inputs, ops, quant_input = (lhs,), (), lhs
    hint = {
        "fusion_kind": "quantize_nvfp4", "encoding": "nvfp4", "per_tensor_scale": per_tensor,
        "groups_per_cta": int(rule.extra_param("quant_groups_per_tile", 64)),
        "quant_num_warps": int(rule.extra_param("quant_num_warps", 4)),
    }
    lhs_hint = lhs.attrs.get("schedule_hint") or {}
    if (
        lhs.op == "builtin.fused_region" and lhs_hint.get("fusion_kind") in ("swiglu", "scaled_swiglu")
        and lhs.id not in protected and len(users[lhs.id]) == 1
    ):
        region = lhs.attrs["region"]
        inputs = tuple(nmap[operand] for operand in lhs.inputs)
        ops = region.nodes[len(region.region.parameters):]
        quant_input = next(node for node in ops if node.id == region.region.outputs[0])
        hint.update(swiglu=True, scaled_swiglu=len(inputs) == 2, gate_first=bool(lhs_hint.get("gate_first", True)),
                    half_width=logical_type(lhs.type).shape[1].fixed_value)
    body = make_node(f"{name}_q", "tensors.quantize", (quant_input,), attrs={"encoding": "nvfp4"})
    return _build_region_node(
        name, inputs, (*ops, body), (body.id,), pattern="norm_quant", schedule_hint=hint, metadata=lhs.metadata,
    ), bool(ops)


def fuse_nvfp4_projection_epilogues(module, hardware, protected, allow):
    nmap = module.node_map
    positions = {node.id: i for i, node in enumerate(module.nodes)}
    users = defaultdict(list)
    for node in module.nodes:
        for operand in node.inputs:
            users[operand].append(node)
    existing = set(nmap)
    retired = set()
    replacements = {}
    variants = tuple(dict.fromkeys(
        rule.variant for rule in hardware.schedule_rules
        if rule.weight_encoding == rule.activation_encoding == "nvfp4" and rule.variant is not None
    ))

    def fresh(base):
        while base in existing:
            base += "_"
        existing.add(base)
        return base

    for mm in module.nodes:
        if (
            mm.op != "math.matmul" or mm.id in protected or mm.id in retired or has_ops(mm.attrs)
            or mm.attrs.get("transpose_a") or not mm.attrs.get("transpose_b")
            or mm.attrs.get("activation_quantization", "none") != "none"
            or not _is_single_owner_float(mm.type)
        ):
            continue
        lhs, weight = (nmap[value] for value in mm.inputs)
        src, dst = logical_type(lhs.type), logical_type(mm.type)
        if (
            not isinstance(weight.type, QuantizedTensorType) or weight.type.encoding.name != "nvfp4"
            or weight.type.layout.kind != "swizzled_mma" or weight.type.layout.tile_shape not in ((), (128, 4))
            or not isinstance(src, TensorType) or src.rank != 2 or src.dtype != DType.BFLOAT16
            or not _is_single_owner_float(lhs.type) or not src.shape[1].is_fixed
            or dst.rank != 2 or not dst.shape[1].is_fixed
        ):
            continue
        epilogue = _projection_epilogue(mm, nmap, users, protected)
        if epilogue is None:
            continue
        operands, body, outputs, hints = epilogue
        if any(positions[node.id] >= positions[mm.id] for node in operands):
            continue
        if len({node.id for node in (lhs, weight, *operands)}) != 2 + len(operands):
            continue
        if any(node.id in retired for node in body) or not allow(
            "matmul_epilogue", "nvfp4_projection_epilogue",
            (mm, *(node for node in body if node.op != "tensors.broadcast_to")),
        ):
            continue
        m, k = src.shape
        width = dst.shape[1].fixed_value
        rule = lookup_schedule_rule(
            hardware, ScheduleProblem("matmul", m=m.maximum or 1, n=width, k=k.fixed_value, dtype=src.dtype,
                                      weight_encoding="nvfp4", activation_encoding="nvfp4"),
            allowed_variants=variants,
        )
        if (rule is None or rule.activation_encoding != "nvfp4"
                or rule.candidate.layout_hint != "swizzled_mma" or k.fixed_value % rule.candidate.tile_k):
            continue
        per_tensor = bool(rule.extra_param("quant_per_tensor_scale", False))
        quant, retire_lhs = _projection_quantizer(
            lhs, rule, fresh(f"{lhs.id}_epilogue_nvfp4_q"),
            per_tensor and not is_transactional_verify(module.metadata), nmap, users, protected,
        )
        if retire_lhs:
            retired.add(lhs.id)
        fused_mm = replace(mm, inputs=(quant.id, weight.id), metadata={})
        fused = _build_region_node(
            outputs[0].id if len(outputs) == 1 else fresh(f"{mm.id}_split"),
            (quant, weight, *operands), (fused_mm, *(replace(node, metadata={}) for node in body)),
            tuple(node.id for node in outputs), pattern="matmul_epilogue",
            schedule_hint={"fusion_kind": "nvfp4_projection_epilogue", "total_width": width, **hints},
            metadata=mm.metadata,
        )
        gets = tuple(
            Node(node.id, "builtin.get_item", (fused.id,), node.type, attrs={"index": index}, metadata=node.metadata)
            for index, node in enumerate(outputs)
        ) if len(outputs) > 1 else ()
        replacements[mm.id] = (quant, fused, *gets)
        retired.update(node.id for node in body)

    if not replacements:
        return list(module.nodes), False
    return [
        item for node in module.nodes if node.id not in retired
        for item in replacements.get(node.id, (node,))
    ], True
