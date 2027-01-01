# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""First-class high-level IR matcher for indirect-bank routed NVFP4 MoE MLP regions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_gated_blocks import (
    _last_axis_half_slice,
    _quant_encoding_name,
    _unpack_silu_mul,
)
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node, _is_single_owner_float
from flagmega.ir.core.model import DType, Node, QuantizedTensorType, TensorLayout, TensorType, logical_type
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


def _is_nvfp4_bank_wait(node: Node | None, component: int) -> bool:
    if node is None or node.op != "mem.bank_wait" or int(node.attrs.get("component", -1)) != component:
        return False
    lt = logical_type(node.type)
    return isinstance(lt, QuantizedTensorType) and lt.encoding.name == "nvfp4"


def _unpack_sigmoid_gate(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    """Unpack sigmoid(gate_logits) from either standalone math.sigmoid or pre_ops."""
    if node.op == "math.sigmoid" and not has_ops(node.attrs) and uses[node.id] == 1 and node.id not in protected:
        src = node_map.get(node.inputs[0])
        if src is not None:
            return src, (replace(node, metadata={}),), (node.id,)
    return None


def _peel_shared_gate_chain(
    cur: Node, gate_in: Node, gate_slot: str, pre_ops: Mapping[str, object],
    out_t, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    bcast_body: list[Node] = []
    bcast_dead: list[str] = []
    g_cur = gate_in
    if (
        g_cur.op == "tensors.broadcast_to" and not has_ops(g_cur.attrs)
        and uses[g_cur.id] == 1 and g_cur.id not in protected
    ):
        nxt = node_map.get(g_cur.inputs[0])
        if nxt is None:
            return None
        bcast_body.append(replace(g_cur, metadata={}))
        bcast_dead.append(g_cur.id)
        g_cur = nxt
    if pre_ops:
        from flagmega.compiler.ops.fused.fuse_hc_regions import _is_single_unary

        if _is_single_unary(pre_ops[gate_slot], "math.sigmoid") is None:
            return None
        gate_src = g_cur
        sig_id = f"{cur.id}_sig"
        sig_body = (Node(sig_id, "math.sigmoid", (gate_src.id,), gate_src.type),)
        sig_dead: tuple[str, ...] = ()
        if bcast_body:
            bcast_body[0] = replace(bcast_body[0], inputs=(sig_id,))
        mul_gate_id = bcast_body[0].id if bcast_body else sig_id
    else:
        unpacked = _unpack_sigmoid_gate(g_cur, node_map, uses, protected)
        if unpacked is None:
            return None
        gate_src, sig_body, sig_dead = unpacked
        mul_gate_id = gate_in.id
    gt = logical_type(gate_src.type)
    if gt.rank not in (1, 2) or gt.shape[0] != out_t.shape[0] or (gt.rank == 2 and gt.shape[1].fixed_value != 1):
        return None
    return gate_src, mul_gate_id, (*sig_body, *bcast_body), (*sig_dead, *bcast_dead)


def _unpack_shared_gated_branch(
    node: Node, out_t, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    """Match optional cast(mul(shared_out, broadcast_to(sigmoid(shared_gate))))."""
    dead: list[str] = []
    body_tail: list[Node] = []
    cur = node
    if cur.op == "tensors.cast" and not has_ops(cur.attrs):
        if uses[cur.id] != 1 or cur.id in protected:
            return None
        inner = node_map.get(cur.inputs[0])
        if inner is None:
            return None
        dead.append(cur.id)
        body_tail.append(replace(cur, metadata={}))
        cur = inner
    if (
        cur.op != "math.mul" or cur.attrs.get("post_ops") or len(cur.inputs) != 2
        or uses[cur.id] != 1 or cur.id in protected
    ):
        return None
    pre_ops = cur.attrs.get("pre_ops") or {}
    if len(pre_ops) > 1:
        return None
    for out_idx, gate_idx, gate_slot in ((0, 1, "rhs"), (1, 0, "lhs")):
        if pre_ops and gate_slot not in pre_ops:
            continue
        shared_out, gate_in = node_map.get(cur.inputs[out_idx]), node_map.get(cur.inputs[gate_idx])
        if shared_out is None or gate_in is None:
            continue
        so_t = logical_type(shared_out.type)
        if so_t.rank != 2 or so_t.shape != out_t.shape:
            continue
        peeled = _peel_shared_gate_chain(cur, gate_in, gate_slot, pre_ops, out_t, node_map, uses, protected)
        if peeled is None:
            continue
        gate_src, mul_gate_id, prefix_body, prefix_dead = peeled
        mul_inputs = (shared_out.id, mul_gate_id) if out_idx == 0 else (mul_gate_id, shared_out.id)
        bare_mul = Node(cur.id, "math.mul", mul_inputs, cur.type)
        return shared_out, gate_src, (*prefix_body, bare_mul, *reversed(body_tail)), (*prefix_dead, cur.id, *dead)
    return None


def _match_routed_core(
    combine: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    if combine.op != "nn.moe_combine" or has_ops(combine.attrs) or not _is_single_owner_float(combine.type):
        return None
    if len(combine.inputs) != 2:
        return None
    down = node_map.get(combine.inputs[0])
    scores = node_map.get(combine.inputs[1])
    if (
        down is None or scores is None or down.op != "nn.grouped_matmul" or has_ops(down.attrs)
        or uses[down.id] != 1 or down.id in protected or len(down.inputs) != 3
    ):
        return None
    act = node_map.get(down.inputs[0])
    w_down = node_map.get(down.inputs[1])
    indices = node_map.get(down.inputs[2])
    if (
        act is None or indices is None or not _is_nvfp4_bank_wait(w_down, 2)
        or uses[act.id] != 1 or act.id in protected or len(act.inputs) != 2
    ):
        return None
    unpacked = _unpack_silu_mul(act, node_map, uses, protected)
    if unpacked is None:
        return None
    gate_id, up_id, extra_dead = unpacked
    gate, up = node_map.get(gate_id), node_map.get(up_id)
    if (
        gate is None or up is None
        or gate.op != "nn.grouped_matmul" or has_ops(gate.attrs)
        or uses[gate.id] != 1 or gate.id in protected or len(gate.inputs) != 3
        or up.op != "nn.grouped_matmul" or has_ops(up.attrs)
        or uses[up.id] != 1 or up.id in protected or len(up.inputs) != 3
    ):
        return None
    x = node_map.get(gate.inputs[0])
    w_gate = node_map.get(gate.inputs[1])
    w_up = node_map.get(up.inputs[1])
    if (
        x is None or up.inputs[0] != x.id
        or gate.inputs[2] != indices.id or up.inputs[2] != indices.id
        or not _is_nvfp4_bank_wait(w_gate, 0) or not _is_nvfp4_bank_wait(w_up, 1)
    ):
        return None
    bank_id = str(w_gate.attrs["bank_id"])
    if str(w_up.attrs["bank_id"]) != bank_id or str(w_down.attrs["bank_id"]) != bank_id:
        return None
    if w_gate.inputs[:2] != w_up.inputs[:2] or w_gate.inputs[:2] != w_down.inputs[:2]:
        return None
    k_dim = logical_type(x.type).shape[-1].fixed_value
    i_dim = logical_type(gate.type).shape[-1].fixed_value
    top_k = logical_type(indices.type).shape[1].fixed_value
    experts = int(w_gate.attrs["logical_shape"][0])
    if k_dim is None or i_dim is None or top_k is None or i_dim != 512 or k_dim % 256 != 0:
        return None
    outer_inputs = (x, indices, scores, w_gate, w_up, w_down)
    if len({n.id for n in outer_inputs}) != 6:
        return None
    silu_node = (
        replace(node_map[extra_dead[0]], metadata={})
        if extra_dead
        else Node(f"{gate.id}_silu", "math.silu", (gate.id,), gate.type)
    )
    bare_act = Node(act.id, "math.mul", (silu_node.id, up.id), act.type)
    body_nodes = (
        replace(gate, metadata={}),
        replace(up, metadata={}),
        silu_node,
        bare_act,
        replace(down, metadata={}),
        replace(combine, metadata={}),
    )
    dead = (gate.id, up.id, *extra_dead, act.id, down.id)
    layer_id_node: Node | None = None
    if w_gate.attrs.get("layer_id") is None:
        slots_node = node_map.get(w_gate.inputs[1])
        resolve_node = node_map.get(slots_node.inputs[0]) if slots_node is not None and slots_node.inputs else None
        if resolve_node is not None and resolve_node.op == "mem.bank_resolve" and len(resolve_node.inputs) == 4:
            layer_id_node = node_map.get(resolve_node.inputs[3])
    hint = {
        "fusion_kind": "routed_nvfp4_mlp",
        "bank_id": bank_id,
        "experts": experts,
        "top_k": top_k,
        "intermediate_size": i_dim,
        "hidden_size": k_dim,
        **(
            {"layer_id": int(w_gate.attrs["layer_id"])}
            if w_gate.attrs.get("layer_id") is not None
            else ({"has_layer_id_input": True} if layer_id_node is not None else {})
        ),
    }
    return outer_inputs, body_nodes, dead, hint, layer_id_node


@register_fusion_matcher(name="FuseRoutedSharedMoeMlp", pattern="routed_moe_mlp", root_op="math.add", order=14)
def _match_routed_shared_moe_mlp(
    node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    if node.op != "math.add" or has_ops(node.attrs) or not _is_single_owner_float(node.type) or len(node.inputs) != 2:
        return None
    out_t = logical_type(node.type)
    if out_t.rank != 2 or not out_t.shape[1].is_fixed:
        return None
    for r_idx, s_idx in ((0, 1), (1, 0)):
        r_node = node_map.get(node.inputs[r_idx])
        s_node = node_map.get(node.inputs[s_idx])
        if r_node is None or s_node is None:
            continue
        r_cast: Node | None = None
        if (
            r_node.op == "tensors.cast" and not has_ops(r_node.attrs)
            and uses[r_node.id] == 1 and r_node.id not in protected
        ):
            r_cast = r_node
            r_node = node_map.get(r_node.inputs[0])
            if r_node is None:
                continue
        if uses[r_node.id] != 1 or r_node.id in protected:
            continue
        core = _match_routed_core(r_node, node_map, uses, protected)
        if core is None:
            continue
        shared = _unpack_shared_gated_branch(s_node, out_t, node_map, uses, protected)
        if shared is None:
            continue
        base_inputs, base_body, base_dead, hint, layer_id_node = core
        shared_out, shared_gate, shared_body, shared_dead = shared
        extra_layer = (layer_id_node,) if layer_id_node is not None else ()
        outer_inputs = (*base_inputs, shared_out, shared_gate, *extra_layer)
        if len({n.id for n in outer_inputs}) != len(outer_inputs):
            continue
        r_tail = (replace(r_cast, metadata={}),) if r_cast is not None else ()
        body = (*base_body, *r_tail, *shared_body, replace(node, metadata={}))
        dead = (
            *base_dead, r_node.id, *((r_cast.id,) if r_cast is not None else ()), *shared_dead,
        )
        chain = tuple(node_map[nid] for nid in dead if nid in node_map) + (node,)
        fused = _build_region_node(
            node.id,
            outer_inputs,
            body,
            (node.id,),
            pattern="routed_moe_mlp",
            schedule_hint={**hint, "has_shared_gate": True},
            metadata=node.metadata,
        )
        return fused, dead, chain, "routed_moe_mlp", "routed_nvfp4_mlp"
    return None


@register_fusion_matcher(name="FuseRoutedMoeMlp", pattern="routed_moe_mlp", root_op="nn.moe_combine", order=15)
def _match_routed_moe_mlp(
    node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    core = _match_routed_core(node, node_map, uses, protected)
    if core is None:
        return None
    outer_inputs, body_nodes, dead, hint, layer_id_node = core
    if layer_id_node is not None:
        outer_inputs = (*outer_inputs, layer_id_node)
        if len({n.id for n in outer_inputs}) != len(outer_inputs):
            return None
    fused = _build_region_node(
        node.id,
        outer_inputs,
        body_nodes,
        (node.id,),
        pattern="routed_moe_mlp",
        schedule_hint=hint,
        metadata=node.metadata,
    )
    chain = tuple(node_map[nid] for nid in dead if nid in node_map) + (node,)
    return fused, dead, chain, "routed_moe_mlp", "routed_nvfp4_mlp"


def _iq4_swiglu_projection(projection, uses, protected):
    return (
        projection is not None and projection.op == "math.matmul"
        and len(projection.inputs) == 2 and uses[projection.id] == 1 and projection.id not in protected
        and not has_ops(projection.attrs)
        and not projection.attrs.get("transpose_a") and projection.attrs.get("transpose_b")
        and not projection.attrs.get("round_product")
        and projection.attrs.get("reduction_order", "relaxed") == "relaxed"
        and projection.attrs.get("activation_quantization") == "ggml_q8_1_fp32"
    )


@register_fusion_matcher(
    name="FuseIQ4XSSwiGLU", pattern="matmul_epilogue", root_op="math.mul", order=54, egraph=False,
)
def _match_iq4_xs_swiglu(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if not _is_single_owner_float(node.type):
        return None
    output = logical_type(node.type)
    if (
        output.dtype != DType.FLOAT32 or output.rank != 2 or output.layout != TensorLayout()
        or output.shape[0].value != 1
    ):
        return None
    width = output.shape[1].value
    if width is None or not 256 <= width <= 1024 or width % 8:
        return None
    unpacked = _unpack_silu_mul(node, node_map, uses, protected)
    if unpacked is None:
        return None
    gate_id, up_id, extra = unpacked
    gate, up = node_map.get(gate_id), node_map.get(up_id)
    if not _iq4_swiglu_projection(gate, uses, protected) or not _iq4_swiglu_projection(up, uses, protected):
        return None
    silu_op = node_map[extra[0]] if extra else next(iter(node.attrs["pre_ops"].values())).nodes[1]
    if silu_op.attrs.get("math_mode", "fast") != "fast":
        return None
    if gate.inputs[0] != up.inputs[0] or gate.inputs[1] == up.inputs[1]:
        return None
    if logical_type(gate.type) != output or logical_type(up.type) != output:
        return None
    source, gate_weight, up_weight = (node_map[i] for i in (*gate.inputs, up.inputs[1]))
    source_type = logical_type(source.type)
    if (
        not _is_single_owner_float(source.type) or source_type.dtype != DType.FLOAT32
        or source_type.rank != 2 or source_type.layout != TensorLayout()
        or source_type.shape[0].value != 1
    ):
        return None
    k = source_type.shape[1].value
    if k is None or not 1536 <= k <= 4096 or k % 512:
        return None
    for weight in (gate_weight, up_weight):
        weight_type = logical_type(weight.type)
        if (
            not isinstance(weight_type, QuantizedTensorType) or weight_type.encoding.name != "iq4_xs"
            or weight.op != "tensors.quantize" or len(weight.inputs) != 1
        ):
            return None
        storage = logical_type(node_map[weight.inputs[0]].type)
        if (
            storage.dtype != DType.UINT8 or storage.layout != TensorLayout()
            or tuple(dim.value for dim in storage.shape) != (width, k // 256 * 136)
        ):
            return None

    silu = replace(silu_op, id=f"{node.id}.gate_silu", inputs=(gate.id,), type=gate.type, metadata={})
    product = Node(node.id, "math.mul", (silu.id, up.id), node.type)
    region = _build_region_node(
        node.id, (source, gate_weight, up_weight),
        (replace(gate, metadata={}), replace(up, metadata={}), silu, product), (product.id,),
        pattern="matmul_epilogue", schedule_hint={"fusion_kind": "iq4_xs_swiglu"},
        metadata={**node.metadata, "kernel_program_kind": "ordinary"},
    )
    region = with_execution_mesh(region, ExecutionMesh.dynamic())
    dead = (gate.id, up.id, *extra)
    chain = (*map(node_map.__getitem__, dead), node)
    return region, dead, chain, "matmul_epilogue", "iq4_xs_swiglu"


def preserve_iq4_xs_swiglu(module):
    """Keep matched SwiGLU epilogues in scalar SSA through layout planning."""
    uses = Counter(i for node in module.nodes for i in node.inputs)
    protected = {i for fn in module.functions for i in (*fn.parameters, *fn.outputs)}
    marked = set()
    for node in module.nodes:
        if node.op != "math.mul":
            continue
        match = _match_iq4_xs_swiglu(node, module.node_map, uses, protected)
        if match is not None:
            marked.update(n.id for n in match[2])
    if not marked:
        return module
    return replace(module, nodes=tuple(
        with_execution_mesh(
            replace(node, metadata={**node.metadata, "iq4_xs_swiglu_candidate": True,
                                    "kernel_program_kind": "ordinary"}),
            ExecutionMesh.dynamic(),
        ) if node.id in marked else node
        for node in module.nodes
    ))


@register_fusion_matcher(name="FuseQ6KSwiGLU", pattern="matmul_epilogue", root_op="math.mul", order=55)
def _match_q6_k_swiglu(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if not _is_single_owner_float(node.type):
        return None
    unpacked = _unpack_silu_mul(node, node_map, uses, protected)
    if unpacked is None:
        return None
    gate_id, up_id, extra = unpacked
    if gate_id == up_id or uses[gate_id] != 1 or uses[up_id] != 1 or gate_id in protected or up_id in protected:
        return None
    gate_s, up_s = node_map.get(gate_id), node_map.get(up_id)
    if gate_s is None or up_s is None or gate_s.inputs != up_s.inputs or len(gate_s.inputs) != 1:
        return None
    mm = node_map.get(gate_s.inputs[0])
    if (
        mm is None or mm.op != "math.matmul" or has_ops(mm.attrs)
        or uses[mm.id] != 2 or mm.id in protected
        or mm.attrs.get("transpose_a") or not mm.attrs.get("transpose_b")
    ):
        return None
    x, w = node_map.get(mm.inputs[0]), node_map.get(mm.inputs[1])
    if x is None or w is None or w.op != "tensors.quantize" or _quant_encoding_name(w) != "q6_k":
        return None
    if len({x.id, w.id}) != 2:
        return None
    g_info = _last_axis_half_slice(gate_s, mm.type)
    u_info = _last_axis_half_slice(up_s, mm.type)
    if g_info is None or u_info is None or g_info[0] == u_info[0]:
        return None
    x_t = logical_type(x.type)
    if not isinstance(x_t, TensorType) or x_t.rank != 2 or not x_t.shape[1].is_fixed:
        return None
    k_val = x_t.shape[1].fixed_value
    half = g_info[1]
    if k_val % 512 != 0 or half % 64 != 0:
        return None
    silu_node = Node(f"{gate_s.id}_silu", "math.silu", (gate_s.id,), gate_s.type)
    mul_node = Node(node.id, "math.mul", (silu_node.id, up_s.id), node.type)
    fused = _build_region_node(
        node.id, (x, w),
        (replace(mm, metadata={}), replace(gate_s, metadata={}), replace(up_s, metadata={}), silu_node, mul_node),
        (mul_node.id,),
        pattern="matmul_epilogue",
        schedule_hint={
            "fusion_kind": "q6_k_swiglu",
            "gate_first": g_info[0] == 0,
            "weight_encoding": "q6_k",
            "hidden_size": k_val,
            "intermediate_size": half,
        },
        metadata=node.metadata,
    )
    dead = (mm.id, gate_s.id, up_s.id, *extra)
    chain = (mm, gate_s, up_s, *(node_map[d] for d in extra), node)
    return fused, dead, chain, "matmul_epilogue", "q6_k_swiglu"


def _slices_feed_swiglu(s0: Node, s1: Node, node_map: Mapping[str, Node], uses: Counter[str]) -> bool:
    if uses[s0.id] != 1 or uses[s1.id] != 1:
        return False
    u0 = next((n for n in node_map.values() if s0.id in n.inputs), None)
    u1 = next((n for n in node_map.values() if s1.id in n.inputs), None)
    if u0 is None or u1 is None:
        return False
    if u0.id == u1.id and u0.op == "math.mul":
        return True
    if u0.op == "math.silu" and u1.op == "math.mul" and u0.id in u1.inputs:
        return True
    return u1.op == "math.silu" and u0.op == "math.mul" and u1.id in u0.inputs


@register_fusion_matcher(
    name="FuseQ6KSplit", pattern="matmul_epilogue", root_op="math.matmul",
    egraph=False, multi_output=True, order=56,
)
def _match_q6_k_split(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if (
        node.op != "math.matmul" or has_ops(node.attrs) or not _is_single_owner_float(node.type)
        or node.id in protected or node.attrs.get("transpose_a") or not node.attrs.get("transpose_b")
    ):
        return None
    if not (2 <= uses[node.id] <= 4):
        return None
    x, w = node_map.get(node.inputs[0]), node_map.get(node.inputs[1])
    if x is None or w is None or w.op != "tensors.quantize" or _quant_encoding_name(w) != "q6_k":
        return None
    if len({x.id, w.id}) != 2:
        return None
    x_t, mm_t = logical_type(x.type), logical_type(node.type)
    if (
        not isinstance(x_t, TensorType) or x_t.rank != 2 or not x_t.shape[1].is_fixed
        or not isinstance(mm_t, TensorType) or mm_t.rank != 2 or not mm_t.shape[1].is_fixed
    ):
        return None
    k_val, n_val = x_t.shape[1].fixed_value, mm_t.shape[1].fixed_value
    if k_val % 512 != 0 or n_val % 128 != 0:
        return None
    from flagmega.ir.ops.tensors.slice import Slice

    slices: list[tuple[Node, range]] = []
    for cand in node_map.values():
        if node.id not in cand.inputs:
            continue
        if cand.op != "tensors.slice" or cand.inputs != (node.id,) or has_ops(cand.attrs):
            return None
        ranges = Slice.ranges(mm_t, cand.attrs)
        if len(ranges) != 1 or ranges[0][0] != 1 or ranges[0][1].step != 1:
            return None
        slices.append((cand, ranges[0][1]))
    if len(slices) != uses[node.id]:
        return None
    ordered = sorted(slices, key=lambda pair: pair[1].start)
    cursor = 0
    for _, r in ordered:
        if r.start != cursor or r.stop <= cursor or (r.stop - r.start) % 128 != 0:
            return None
        cursor = r.stop
    if cursor != n_val:
        return None
    if len(ordered) == 2 and ordered[0][1].stop * 2 == n_val and _slices_feed_swiglu(
        ordered[0][0], ordered[1][0], node_map, uses,
    ):
        return None
    fused_id = f"{node.id}_q6k_split"
    while fused_id in node_map:
        fused_id += "_"
    body = (replace(node, metadata={}), *(replace(sl, metadata={}) for sl, _ in ordered))
    out_ids = tuple(sl.id for sl, _ in ordered)
    fused = _build_region_node(
        fused_id, (x, w), body, out_ids,
        pattern="matmul_epilogue",
        schedule_hint={
            "fusion_kind": "q6_k_split",
            "weight_encoding": "q6_k",
            "hidden_size": k_val,
            "total_width": n_val,
            "split_ends": tuple(r.stop for _, r in ordered),
        },
        metadata=node.metadata,
    )
    gets = tuple(
        Node(sl.id, "builtin.get_item", (fused.id,), sl.type, attrs={"index": idx}, metadata=sl.metadata)
        for idx, (sl, _) in enumerate(ordered)
    )
    dead = tuple(sl.id for sl, _ in ordered)
    chain = (node, *(sl for sl, _ in ordered))
    return (fused, *gets), dead, chain, "matmul_epilogue", "q6_k_split"
