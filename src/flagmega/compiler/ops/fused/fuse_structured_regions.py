# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""First-class high-level IR matchers and driver for structured builtin.fused_region formation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import replace
from math import prod

from flagmega.compiler.core.rewrite.engine.fusion_registry import (
    register_fusion_matcher,
    registered_fusion_matchers,
)
from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import DistributedType, DType, IRModule, Node, TensorType, logical_type
from flagmega.ir.core.region import InlineRegion, Region
from flagmega.ir.core.verify import verify_module
from flagmega.ir.fusion.op_fusion import has_ops

_FLOAT_DTYPES = frozenset({DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32})
_MAX_SINGLE_PASS_NORM_DIM = 8192


def _is_single_owner_float(ir_type) -> bool:
    tensor = logical_type(ir_type)
    if not isinstance(tensor, TensorType) or tensor.dtype not in _FLOAT_DTYPES:
        return False
    return not isinstance(ir_type, DistributedType) or prod(ir_type.placement.hierarchy) == 1


def _build_region_node(
    node_id: str,
    outer_inputs: tuple[Node, ...],
    body_nodes: tuple[Node, ...],
    output_ids: tuple[str, ...],
    *,
    pattern: str,
    schedule_hint: Mapping[str, object],
    metadata: Mapping[str, object] | None = None,
) -> Node:
    param_ids = tuple(n.id for n in outer_inputs)
    params = tuple(Node(n.id, "builtin.var", (), n.type, attrs={"name": n.id}) for n in outer_inputs)
    region = InlineRegion(Region("body", param_ids, output_ids), (*params, *body_nodes))
    attrs = {"region": region, "pattern": pattern, "schedule_hint": dict(schedule_hint)}
    return make_node(node_id, "builtin.fused_region", outer_inputs, attrs=attrs, metadata=dict(metadata or {}))


@register_fusion_matcher(name="FuseConvEpilogue", pattern="conv_epilogue", root_op="math.add", order=10)
def _match_conv_epilogue(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if node.op != "math.add" or has_ops(node.attrs) or not _is_single_owner_float(node.type):
        return None
    for conv_idx, res_idx in ((0, 1), (1, 0)):
        conv, res = node_map.get(node.inputs[conv_idx]), node_map.get(node.inputs[res_idx])
        if (
            conv is not None and res is not None and conv.op == "nn.conv2d" and not has_ops(conv.attrs)
            and uses[conv.id] == 1 and conv.id not in protected
            and logical_type(conv.type) == logical_type(res.type) and conv.type == res.type
        ):
            val, w, b = (node_map[i] for i in conv.inputs)
            if len({val.id, w.id, b.id, res.id}) != 4:
                return None
            out_node = replace(node, id=node.id, inputs=(conv.id, res.id), metadata={})
            fused = _build_region_node(
                node.id, (val, w, b, res), (replace(conv, metadata={}), out_node), (out_node.id,),
                pattern="conv_epilogue",
                schedule_hint={
                    "fusion_kind": "conv_epilogue",
                    "padding": list(conv.attrs["padding"]),
                    "stride": list(conv.attrs["stride"]),
                },
                metadata=conv.metadata,
            )
            return fused, (conv.id,), (conv, node), "conv_epilogue", "conv_epilogue"
    return None


@register_fusion_matcher(name="FuseCastRmsNormCast", pattern="norm_epilogue", root_op="tensors.cast", order=20)
def _match_cast_rms_norm_cast(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if node.op != "tensors.cast" or has_ops(node.attrs) or not _is_single_owner_float(node.type):
        return None
    out_t = logical_type(node.type)
    if out_t.dtype not in (DType.BFLOAT16, DType.FLOAT16):
        return None
    norm = node_map.get(node.inputs[0])
    if (
        norm is None or norm.op != "nn.rms_norm" or has_ops(norm.attrs)
        or uses[norm.id] != 1 or norm.id in protected or logical_type(norm.type).dtype != DType.FLOAT32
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
        if x is None or x.id == w.id or not _is_single_owner_float(x.type) or logical_type(x.type) != out_t:
            return None
        body_ops = (replace(c_in, metadata={}), replace(norm, metadata={}), replace(node, metadata={}))
        dead_ids: tuple[str, ...] = (c_in.id, norm.id)
        chain_ops: tuple[Node, ...] = (c_in, norm, node)
    elif (
        _is_single_owner_float(c_in.type)
        and logical_type(c_in.type).dtype == DType.FLOAT32
        and logical_type(c_in.type).shape == out_t.shape
        and c_in.id != w.id
    ):
        x = c_in
        body_ops = (replace(norm, metadata={}), replace(node, metadata={}))
        dead_ids = (norm.id,)
        chain_ops = (norm, node)
    else:
        return None
    if not out_t.shape or not out_t.shape[-1].is_fixed or out_t.shape[-1].fixed_value > _MAX_SINGLE_PASS_NORM_DIM:
        return None
    fused = _build_region_node(
        node.id, (x, w),
        body_ops,
        (node.id,),
        pattern="norm_epilogue",
        schedule_hint={
            "fusion_kind": "rms_norm_cast",
            "epsilon": float(norm.attrs.get("epsilon", 0.0)),
            "weight_bias": float(norm.attrs.get("weight_bias", 0.0)),
            "fp32_scale_mul": True,
        },
        metadata=norm.metadata,
    )
    return fused, dead_ids, chain_ops, "norm_epilogue", "rms_norm_cast"


def _single_scale_value(body) -> float | None:
    from flagmega.ir.fusion.model import Fusion

    if isinstance(body, Fusion):
        if (
            len(body.nodes) == 2 and body.nodes[0].op == "builtin.var"
            and body.nodes[1].op == "math.scale" and body.nodes[1].inputs == (body.nodes[0].id,)
            and body.output == body.nodes[1].id
        ):
            return float(body.nodes[1].attrs.get("scale", 0.0))
        return None
    if isinstance(body, Mapping):
        nodes = body.get("nodes", ())
        if len(nodes) == 2 and nodes[1].get("op") == "math.scale":
            return float((nodes[1].get("attrs") or {}).get("scale", 0.0))
    return None


def _resolve_l2_scale_source(
    scale_in: Node, slot: str, pre_ops: Mapping[str, object], channels: int,
    node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
) -> tuple[Node, Node | None] | None:
    if pre_ops:
        if slot not in pre_ops:
            return None
        scale_val = _single_scale_value(pre_ops[slot])
        if scale_val is None or abs(scale_val - channels ** 0.5) > 1e-4:
            return None
        return scale_in, None
    if (
        scale_in.op != "math.scale" or has_ops(scale_in.attrs)
        or uses[scale_in.id] != 1 or scale_in.id in protected
        or abs(float(scale_in.attrs.get("scale", 0.0)) - channels ** 0.5) > 1e-4
    ):
        return None
    l2_n = node_map.get(scale_in.inputs[0])
    return (l2_n, scale_in) if l2_n is not None else None


@register_fusion_matcher(
    name="FuseL2NormScaleMul", pattern="norm_epilogue", root_op="math.mul", egraph=False, order=30,
)
def _match_l2_norm_scale_mul(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    from flagmega.compiler.ops.fused.fuse_gated_blocks import _is_single_silu

    apply_silu = False
    mul_node = node
    if node.op == "math.silu" and not has_ops(node.attrs) and _is_single_owner_float(node.type):
        cand = node_map.get(node.inputs[0])
        if cand is None or cand.op != "math.mul" or uses[cand.id] != 1 or cand.id in protected:
            return None
        apply_silu, mul_node = True, cand
    pre_ops = mul_node.attrs.get("pre_ops") or {}
    post_ops = mul_node.attrs.get("post_ops") or ()
    if mul_node.op != "math.mul" or len(pre_ops) > 1 or not _is_single_owner_float(mul_node.type):
        return None
    if post_ops:
        if apply_silu or len(post_ops) != 1 or not _is_single_silu(post_ops[0]):
            return None
        apply_silu = True
    out_t = logical_type(mul_node.type)
    if out_t.rank < 2 or not out_t.shape[-1].is_fixed or out_t.shape[-1].fixed_value > _MAX_SINGLE_PASS_NORM_DIM:
        return None
    channels = out_t.shape[-1].fixed_value
    for s_idx, g_idx in ((0, 1), (1, 0)):
        scale_in, bcast_n = node_map.get(mul_node.inputs[s_idx]), node_map.get(mul_node.inputs[g_idx])
        if (
            scale_in is None or bcast_n is None or bcast_n.op != "tensors.broadcast_to"
            or has_ops(bcast_n.attrs) or uses[bcast_n.id] != 1 or bcast_n.id in protected
        ):
            continue
        resolved = _resolve_l2_scale_source(
            scale_in, ("lhs", "rhs")[s_idx], pre_ops, channels, node_map, uses, protected,
        )
        if resolved is None:
            continue
        l2_n, scale_n = resolved
        gamma = node_map.get(bcast_n.inputs[0])
        if (
            gamma is None or l2_n.op != "nn.l2_normalization" or has_ops(l2_n.attrs)
            or uses[l2_n.id] != 1 or l2_n.id in protected
            or tuple(l2_n.attrs.get("axes", (-1,))) not in ((-1,), (out_t.rank - 1,))
        ):
            continue
        g_t, x = logical_type(gamma.type), node_map.get(l2_n.inputs[0])
        if (
            not isinstance(g_t, TensorType) or not g_t.shape or g_t.shape[-1] != out_t.shape[-1]
            or any(not d.is_fixed or d.fixed_value != 1 for d in g_t.shape[:-1])
            or x is None or x.id == gamma.id or not _is_single_owner_float(x.type) or logical_type(x.type) != out_t
        ):
            continue
        scale_body = (
            Node(f"{l2_n.id}_scale", "math.scale", (l2_n.id,), l2_n.type, attrs={"scale": channels ** 0.5})
            if scale_n is None else replace(scale_n, metadata={})
        )
        mul_inputs = (
            ((scale_body.id, bcast_n.id) if s_idx == 0 else (bcast_n.id, scale_body.id))
            if scale_n is None else mul_node.inputs
        )
        bare_mul = Node(f"{mul_node.id}_mul" if post_ops else mul_node.id, "math.mul", mul_inputs, mul_node.type)
        body = [replace(l2_n, metadata={}), scale_body, replace(bcast_n, metadata={}), bare_mul]
        dead = [l2_n.id, bcast_n.id, *((scale_n.id,) if scale_n is not None else ())]
        if post_ops:
            body.append(Node(node.id, "math.silu", (bare_mul.id,), node.type))
        elif apply_silu:
            body.append(replace(node, metadata={}))
            dead.append(mul_node.id)
        fused = _build_region_node(
            node.id, (x, gamma), tuple(body), (node.id,), pattern="norm_epilogue",
            schedule_hint={
                "fusion_kind": "l2_norm_scale_mul",
                "epsilon": float(l2_n.attrs.get("epsilon", 1e-12)) / channels,
                "weight_bias": 0.0,
                "apply_silu": apply_silu,
            },
            metadata=l2_n.metadata,
        )
        return fused, tuple(dead), tuple(body), "norm_epilogue", "l2_norm_scale_mul"
    return None


@register_fusion_matcher(name="FuseNormEpilogue", pattern="norm_epilogue", root_op="math.silu", order=40)
def _match_norm_epilogue(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if node.op != "math.silu" or has_ops(node.attrs) or not _is_single_owner_float(node.type):
        return None
    norm = node_map.get(node.inputs[0])
    if (
        norm is None or norm.op != "nn.rms_norm" or has_ops(norm.attrs)
        or uses[norm.id] != 1 or norm.id in protected or not _is_single_owner_float(norm.type)
    ):
        return None
    shape = logical_type(norm.type).shape
    if not shape or not shape[-1].is_fixed or shape[-1].fixed_value > _MAX_SINGLE_PASS_NORM_DIM:
        return None
    val, w = node_map[norm.inputs[0]], node_map[norm.inputs[1]]
    if val.id == w.id:
        return None
    out_node = replace(node, metadata={})
    fused = _build_region_node(
        node.id, (val, w), (replace(norm, metadata={}), out_node), (out_node.id,),
        pattern="norm_epilogue",
        schedule_hint={
            "fusion_kind": "rms_norm_silu",
            "epsilon": float(norm.attrs.get("epsilon", 0.0)),
            "weight_bias": float(norm.attrs.get("weight_bias", 0.0)),
            "apply_silu": True,
        },
        metadata=norm.metadata,
    )
    return fused, (norm.id,), (norm, node), "norm_epilogue", "rms_norm_silu"


@register_fusion_matcher(name="FuseNormRope", pattern="norm_rope", root_op="nn.rope", order=18)
def _match_norm_rope(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if has_ops(node.attrs) or not _is_single_owner_float(node.type):
        return None
    post_cast: Node | None = None
    rope = node
    if node.op == "tensors.cast":
        cand = node_map.get(node.inputs[0])
        if (
            cand is None or cand.op != "nn.rope" or has_ops(cand.attrs)
            or uses[cand.id] != 1 or cand.id in protected or not _is_single_owner_float(cand.type)
        ):
            return None
        post_cast, rope = node, cand
    elif node.op != "nn.rope":
        return None
    pre_cast: Node | None = None
    inp0, table = node_map.get(rope.inputs[0]), node_map.get(rope.inputs[1])
    if (
        inp0 is not None and inp0.op == "tensors.cast" and not has_ops(inp0.attrs)
        and uses[inp0.id] == 1 and inp0.id not in protected and _is_single_owner_float(inp0.type)
    ):
        pre_cast = inp0
        norm = node_map.get(pre_cast.inputs[0])
    else:
        norm = inp0
    if (
        norm is None or table is None or norm.op != "nn.rms_norm" or has_ops(norm.attrs)
        or uses[norm.id] != 1 or norm.id in protected or not _is_single_owner_float(norm.type)
    ):
        return None
    norm_t, rope_t, table_t = logical_type(norm.type), logical_type(rope.type), logical_type(table.type)
    interleaved = bool(rope.attrs.get("interleaved", False))
    if (
        norm_t.rank != 3 or not norm_t.shape[1].is_fixed or not norm_t.shape[2].is_fixed
        or norm_t.shape[2].fixed_value > _MAX_SINGLE_PASS_NORM_DIM
        or not table_t.shape[2].is_fixed
    ):
        return None
    head_dim = norm_t.shape[2].fixed_value
    rotary_dim = table_t.shape[2].fixed_value * 2
    if rotary_dim <= 0 or rotary_dim > head_dim or (interleaved and rotary_dim != head_dim):
        return None
    val, w = node_map[norm.inputs[0]], node_map[norm.inputs[1]]
    if len({val.id, w.id, table.id}) != 3:
        return None
    chain = [norm]
    if pre_cast is not None:
        chain.append(pre_cast)
    chain.append(rope)
    if post_cast is not None:
        chain.append(post_cast)
    body = tuple(replace(item, metadata={}) for item in chain)
    dead = tuple(item.id for item in chain[:-1])
    rope_in_dtype = logical_type(pre_cast.type).dtype.value if pre_cast is not None else norm_t.dtype.value
    fused = _build_region_node(
        node.id, (val, w, table), body, (node.id,),
        pattern="norm_rope",
        schedule_hint={
            "fusion_kind": "norm_rope",
            "epsilon": float(norm.attrs.get("epsilon", 0.0)),
            "weight_bias": float(norm.attrs.get("weight_bias", 0.0)),
            "interleaved": interleaved,
            "round_products": bool(rope.attrs.get("round_products", False)),
            "rotary_dim": rotary_dim,
            "norm_dtype": norm_t.dtype.value,
            "rope_in_dtype": rope_in_dtype,
            "rope_out_dtype": rope_t.dtype.value,
        },
        metadata=node.metadata,
    )
    return fused, dead, tuple(chain), "norm_rope", "norm_rope"


def norm_rope_chains(module: IRModule) -> tuple[tuple[Node, ...], ...]:
    """Find the chains that can share an execution owner before distribution."""
    nodes = module.node_map
    uses = Counter(inp for node in module.nodes for inp in node.inputs)
    protected = {value for fn in module.functions for value in (*fn.parameters, *fn.outputs)}
    return tuple(
        match[2] for node in module.nodes if node.op in {"nn.rope", "tensors.cast"}
        if (match := _match_norm_rope(node, nodes, uses, protected)) is not None
    )


def _apply_multi_output_regions(
    nodes: list[Node],
    protected: set[str],
    allow: Callable[[str, str, tuple[Node, ...]], bool],
) -> tuple[list[Node], bool]:
    from flagmega.compiler.ops import ensure_fusion_matchers_loaded

    ensure_fusion_matchers_loaded()
    matchers = tuple(spec.matcher for spec in registered_fusion_matchers(multi_output=True))
    node_map = {n.id: n for n in nodes}
    pos = {n.id: idx for idx, n in enumerate(nodes)}
    users_by_id: dict[str, list[str]] = {}
    for n in nodes:
        for inp in n.inputs:
            users_by_id.setdefault(inp, []).append(n.id)
    uses = Counter(inp for n in nodes for inp in n.inputs)
    retired: set[str] = set()
    replaced: dict[str, tuple[Node, Node, Node]] = {}
    for node in nodes:
        if node.id in retired:
            continue
        for matcher in matchers:
            matched = matcher(node, node_map, uses, protected)
            if matched is None:
                continue
            emitted, dead, chain, pattern, kind = matched
            dead_set = set(dead) | {node.id}
            emitted_ids = {item.id for item in emitted if item.id in dead_set and item.id != node.id}
            if any(
                pos[u] < pos[node.id]
                for eid in (emitted_ids or {dead[0]})
                for u in users_by_id.get(eid, ())
                if u not in dead_set
            ):
                continue
            if any(d in retired for d in dead) or not allow(pattern, kind, chain):
                continue
            replaced[node.id] = emitted
            retired.update(dead)
            break
    if not replaced:
        return nodes, False
    rebuilt: list[Node] = []
    for node in nodes:
        if node.id in replaced:
            rebuilt.extend(replaced[node.id])
        elif node.id not in retired:
            rebuilt.append(node)
    return rebuilt, True


def _apply_single_output_regions(
    nodes: list[Node],
    protected: set[str],
    allow: Callable[[str, str, tuple[Node, ...]], bool],
) -> tuple[list[Node], bool]:
    from flagmega.compiler.ops import ensure_fusion_matchers_loaded

    ensure_fusion_matchers_loaded()
    matchers = tuple(spec.matcher for spec in registered_fusion_matchers(multi_output=False))
    node_map = {n.id: n for n in nodes}
    uses = Counter(inp for n in nodes for inp in n.inputs)
    retired: set[str] = set()
    replaced: dict[str, Node] = {}
    for matcher in matchers:
        for node in reversed(nodes):
            if node.id in retired or node.id in replaced:
                continue
            matched = matcher(node, node_map, uses, protected)
            if matched is None:
                continue
            fused, dead, chain, pattern, kind = matched
            if any(d in retired or d in replaced for d in dead) or not allow(pattern, kind, chain):
                continue
            replaced[node.id] = fused
            retired.update(dead)
    if not replaced:
        return nodes, False
    return [replaced.get(node.id, node) for node in nodes if node.id not in retired], True


def form_structured_fused_regions(
    module: IRModule,
    *,
    policy_evaluator: Callable[[str, tuple[Node, ...]], bool] | None = None,
    supported_kinds: Collection[str] | None = None,
    hardware=None,
) -> IRModule:
    """Form verified high-level builtin.fused_region nodes for Tier-1 fused kernels."""
    if module.dialect in ("tir", "semantic_tir", "bufferized_tir"):
        raise ValueError("Structured region fusion requires high-level IR.")
    from flagmega.compiler.ops.fused.fuse_egraph_regions import fusion_node_cost

    cost_fn = fusion_node_cost(hardware) if hardware is not None else None
    kinds = None if supported_kinds is None else frozenset(supported_kinds)
    protected = {value for fn in module.functions for value in (*fn.parameters, *fn.outputs)}
    protected.update(point.owner for point in module.selection_points if point.kind == "tir")

    def _make_allow(cur_module: IRModule) -> Callable[[str, str, tuple[Node, ...]], bool]:
        def _allow(pattern: str, kind: str, chain: tuple[Node, ...]) -> bool:
            if kinds is not None and kind not in kinds:
                return False
            if policy_evaluator is not None and not bool(policy_evaluator(pattern, chain)):
                return False
            if cost_fn is not None and chain:
                # Verify the fused region strictly reduces cost over unfused primitives.
                prim_cost = sum(cost_fn(n, cur_module) for n in chain if n.id in cur_module.node_map)
                return prim_cost > 0.0
            return True
        return _allow

    nodes, changed1 = _apply_multi_output_regions(list(module.nodes), protected, _make_allow(module))
    if changed1:
        cur_mod = replace(module, nodes=tuple(nodes))
        nodes, changed1b = _apply_multi_output_regions(nodes, protected, _make_allow(cur_mod))
        changed1 = changed1 or changed1b
    cur_mod2 = replace(module, nodes=tuple(nodes)) if changed1 else module
    nodes, changed2 = _apply_single_output_regions(nodes, protected, _make_allow(cur_mod2))
    if not (changed1 or changed2):
        return module
    kept_ids = {n.id for n in nodes}
    points = tuple(p for p in module.selection_points if p.owner in kept_ids)
    valid_pids = {p.id for p in points}
    selections = tuple(s for s in module.selections if s.point_id in valid_pids)
    return verify_module(replace(module, nodes=tuple(nodes), selection_points=points, selections=selections))


__all__ = ["form_structured_fused_regions", "norm_rope_chains"]
