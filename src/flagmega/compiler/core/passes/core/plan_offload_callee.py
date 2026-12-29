# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reusable-callee tiered expert-bank discovery and lowering for plan_offload."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

from flagmega.ir import DType, IRModule, Node, QuantizedTensorType, TensorType, tensor_type
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.core.model import Function, TupleType, effect
from flagmega.ir.core.node import PURE
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.quantized_type import StorageLayout

_PLANAR_EXPERT_LAYOUT = StorageLayout("planar_expert", alignment_bytes=128)
_BANK_ROOT_ORDER = ("resident_base", "cold_mapped_base", "layer_desc", "expert_offsets")


@dataclass(frozen=True)
class CalleeExpertSite:
    callee: Function
    indices_id: str
    gmm_nodes: tuple[Node, ...]
    bank_param_indices: tuple[int, ...]
    call_nodes: tuple[Node, ...]
    num_experts: int
    top_k: int
    component_shapes: tuple[tuple[int, int], ...]
    logical_dtype: str
    encoding: str | None
    drop_node_ids: frozenset[str] = frozenset()


def _weight_param_indices(
    w_id: str, node_map: dict[str, Node], param_index: dict[str, int],
) -> tuple[tuple[int, ...], tuple[str, ...]] | None:
    if w_id in param_index:
        return (param_index[w_id],), ()
    w_node = node_map.get(w_id)
    if (
        w_node is not None
        and w_node.op == "tensors.quantize"
        and w_node.inputs
        and all(inp in param_index for inp in w_node.inputs)
    ):
        return tuple(param_index[inp] for inp in w_node.inputs), (w_id,)
    return None


def discover_callee_expert_site(module: IRModule, entry: Function) -> CalleeExpertSite | None:
    """Find a reusable callee whose grouped_matmul expert weights come from its formal parameters."""
    node_map = module.node_map
    calls_by_callee: dict[str, list[Node]] = defaultdict(list)
    for node in function_nodes(module, entry):
        if node.op == "builtin.call":
            calls_by_callee[str(node.attrs.get("callee", ""))].append(node)

    for callee_name, calls in calls_by_callee.items():
        callee = module.function_map.get(callee_name)
        if callee is None or not calls:
            continue
        param_index = {pid: i for i, pid in enumerate(callee.parameters)}
        by_indices: dict[str, list[Node]] = defaultdict(list)
        param_map: dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {}
        for node in function_nodes(module, callee):
            if node.op != "nn.grouped_matmul":
                continue
            resolved = _weight_param_indices(node.inputs[1], node_map, param_index)
            if resolved is None:
                continue
            param_map[node.id] = resolved
            by_indices[node.inputs[2]].append(node)
        if len(by_indices) != 1:
            continue
        indices_id, gmm_list = next(iter(by_indices.items()))
        gmm_nodes = tuple(gmm_list)
        bank_indices = tuple(idx for n in gmm_nodes for idx in param_map[n.id][0])
        drop_nodes = frozenset(nid for n in gmm_nodes for nid in param_map[n.id][1])
        if len(set(bank_indices)) != len(bank_indices):
            continue
        indices_type = tensor_of(node_map[indices_id].type)
        top_k = indices_type.shape[1].fixed_value
        if top_k is None:
            continue
        first_wtype = node_map[gmm_nodes[0].inputs[1]].type
        if isinstance(first_wtype, QuantizedTensorType):
            logical_dtype = first_wtype.logical_dtype.value
            encoding: str | None = first_wtype.encoding.name
        elif isinstance(first_wtype, TensorType):
            logical_dtype = first_wtype.dtype.value
            encoding = None
        else:
            continue
        num_experts = first_wtype.shape[0].fixed_value
        if num_experts is None:
            continue
        shapes: list[tuple[int, int]] = []
        valid = True
        for node in gmm_nodes:
            wtype = node_map[node.inputs[1]].type
            w_enc = wtype.encoding.name if isinstance(wtype, QuantizedTensorType) else None
            if (w_enc != encoding or wtype.shape[0].fixed_value != num_experts
                    or wtype.shape[1].fixed_value is None or wtype.shape[2].fixed_value is None):
                valid = False
                break
            shapes.append((int(wtype.shape[1].fixed_value), int(wtype.shape[2].fixed_value)))
        if not valid:
            continue
        return CalleeExpertSite(
            callee=callee,
            indices_id=indices_id,
            gmm_nodes=gmm_nodes,
            bank_param_indices=bank_indices,
            call_nodes=tuple(calls),
            num_experts=int(num_experts),
            top_k=int(top_k),
            component_shapes=tuple(shapes),
            logical_dtype=logical_dtype,
            encoding=encoding,
            drop_node_ids=drop_nodes,
        )
    return None


def rewrite_callee_bank_ops(
    module: IRModule,
    entry: Function,
    site: CalleeExpertSite,
    root_nodes: list[Node],
    new_entry_params: list[str],
    root_ids: dict[str, str],
    fresh_id,
    *,
    stage_bytes: int,
    stage_mode: str,
    cache_enabled: bool,
) -> tuple[tuple[Function, ...], tuple[Node, ...]]:
    """Rewrite a reusable callee once with dynamic layer_id + bank_roots, and update all callsites."""
    node_map = module.node_map
    callee = site.callee
    drop_indices = set(site.bank_param_indices)
    drop_param_ids = {callee.parameters[i] for i in drop_indices} | set(site.drop_node_ids)

    layer_param_id = fresh_id(f"{callee.name}_layer_id")
    layer_param_node = Node(
        id=layer_param_id,
        op="builtin.var",
        inputs=(),
        type=tensor_type(DType.INT32, ()),
        attrs={"name": layer_param_id},
        metadata={"function_parameter": callee.name},
    )
    root_type_map = {n.id: n.type for n in root_nodes}
    for rid in root_ids.values():
        if rid not in root_type_map:
            root_type_map[rid] = node_map[rid].type

    callee_root_nodes: list[Node] = []
    callee_root_ids: dict[str, str] = {}
    root_names = tuple(r for r in _BANK_ROOT_ORDER if r in root_ids) + tuple(
        r for r in root_ids if r not in _BANK_ROOT_ORDER
    )
    for rname in root_names:
        cid = fresh_id(f"{callee.name}_{rname}")
        callee_root_ids[rname] = cid
        callee_root_nodes.append(Node(
            id=cid,
            op="builtin.var",
            inputs=(),
            type=root_type_map[root_ids[rname]],
            attrs={"name": cid},
            metadata={"function_parameter": callee.name},
        ))

    indices_type = tensor_of(node_map[site.indices_id].type)
    slots_type = tensor_type(DType.INT64, indices_type.shape)
    miss_type = tensor_type(DType.INT64, indices_type.shape)
    resolve_id = fresh_id(f"{callee.name}_bank_resolve")
    slots_id = fresh_id(f"{callee.name}_bank_slots")
    miss_id = fresh_id(f"{callee.name}_bank_miss")
    stage_id = fresh_id(f"{callee.name}_bank_stage")
    bank_emitted: list[Node] = [
        Node(
            id=resolve_id,
            op="mem.bank_resolve",
            inputs=(
                callee_root_ids["expert_offsets"],
                site.indices_id,
                callee_root_ids["layer_desc"],
                layer_param_id,
            ),
            type=TupleType((slots_type, miss_type)),
            effect=effect("read_write", "bank_cache") if cache_enabled else PURE,
            attrs={
                "layer_id": None, "bank_id": "experts",
                "num_experts": site.num_experts, "top_k": site.top_k, "cache_enabled": cache_enabled,
            },
        ),
        Node(id=slots_id, op="builtin.get_item", inputs=(resolve_id,), type=slots_type, attrs={"index": 0}),
        Node(id=miss_id, op="builtin.get_item", inputs=(resolve_id,), type=miss_type, attrs={"index": 1}),
        Node(
            id=stage_id,
            op="mem.bank_stage_async",
            inputs=(
                (callee_root_ids["cold_mapped_base"], miss_id, slots_id, callee_root_ids["resident_base"])
                if cache_enabled
                else (callee_root_ids["cold_mapped_base"], miss_id)
            ),
            type=tensor_type(DType.UINT8, (stage_bytes,)),
            effect=effect("read_write", "bank_stage"),
            attrs={
                "layer_id": None, "bank_id": "experts",
                "stage_bytes": stage_bytes, "mode": stage_mode,
            },
        ),
    ]
    staged_weight_for: dict[str, str] = {}
    for comp_idx, gmm_node in enumerate(site.gmm_nodes):
        orig_wtype = node_map[gmm_node.inputs[1]].type
        wait_id = fresh_id(f"{callee.name}_bank_wait_c{comp_idx}")
        if isinstance(orig_wtype, QuantizedTensorType):
            wait_type = QuantizedTensorType(
                orig_wtype.logical_dtype, orig_wtype.shape, orig_wtype.encoding, layout=_PLANAR_EXPERT_LAYOUT,
            )
            enc_attr = orig_wtype.encoding.to_data()
        else:
            wait_type = orig_wtype
            enc_attr = None
        bank_emitted.append(Node(
            id=wait_id, op="mem.bank_wait",
            inputs=(stage_id, slots_id, callee_root_ids["resident_base"], callee_root_ids["cold_mapped_base"]),
            type=wait_type, effect=effect("read", "bank_stage"),
            attrs={
                "logical_shape": (site.num_experts, *site.component_shapes[comp_idx]),
                "logical_dtype": site.logical_dtype, "encoding": enc_attr,
                "component": comp_idx, "layer_id": None, "bank_id": "experts",
            },
        ))
        staged_weight_for[gmm_node.id] = wait_id

    first_gmm_id = site.gmm_nodes[0].id
    call_layer_index = {call.id: idx for idx, call in enumerate(site.call_nodes)}
    ordered_nodes: list[Node] = [*root_nodes, layer_param_node, *callee_root_nodes]
    for node in module.nodes:
        if node.id in drop_param_ids:
            continue
        if node.id == first_gmm_id:
            ordered_nodes.extend(bank_emitted)
        if node.id in staged_weight_for:
            ordered_nodes.append(replace(
                node,
                inputs=(node.inputs[0], staged_weight_for[node.id], *node.inputs[2:]),
                metadata={**node.metadata, "tiered_bank": "experts"},
            ))
        elif node.id in call_layer_index:
            layer_idx = call_layer_index[node.id]
            const_id = fresh_id(f"offload_layer_{layer_idx}")
            ordered_nodes.append(Node(
                id=const_id,
                op="builtin.scalar_const",
                inputs=(),
                type=tensor_type(DType.INT32, ()),
                attrs={"value": layer_idx},
            ))
            kept_args = tuple(arg for i, arg in enumerate(node.inputs) if i not in drop_indices)
            appended = (const_id, *(root_ids[r] for r in root_names))
            ordered_nodes.append(replace(
                node,
                inputs=(*kept_args, *appended),
                effect=effect("read_write", "bank_stage"),
            ))
        else:
            ordered_nodes.append(node)

    kept_callee_params = tuple(p for i, p in enumerate(callee.parameters) if i not in drop_indices)
    new_callee = replace(
        callee,
        parameters=(*kept_callee_params, layer_param_id, *(callee_root_ids[r] for r in root_names)),
    )
    new_entry = replace(entry, parameters=tuple(new_entry_params))
    new_functions = tuple(
        new_entry if fn.name == entry.name else (new_callee if fn.name == callee.name else fn)
        for fn in module.functions
    )
    return new_functions, tuple(ordered_nodes)


def emit_group_bank_ops(g, node_map: dict[str, Node], root_ids: dict[str, str],
                        fresh_id, *, stage_bytes: int, stage_mode: str, cache_enabled: bool):
    """Emit per-layer mem.bank_resolve, mem.bank_stage_async, and mem.bank_wait ops in entry."""
    indices_type = tensor_of(node_map[g.indices_id].type)
    slots_type = tensor_type(DType.INT64, indices_type.shape)
    miss_type = tensor_type(DType.INT64, indices_type.shape)
    resolve_id = fresh_id(f"bank_resolve_l{g.layer_id}")
    slots_id = fresh_id(f"bank_slots_l{g.layer_id}")
    miss_id = fresh_id(f"bank_miss_l{g.layer_id}")
    stage_id = fresh_id(f"bank_stage_l{g.layer_id}")
    emitted: list[Node] = [
        Node(
            id=resolve_id,
            op="mem.bank_resolve",
            inputs=(root_ids["expert_offsets"], g.indices_id, root_ids["layer_desc"]),
            type=TupleType((slots_type, miss_type)),
            effect=effect("read_write", "bank_cache") if cache_enabled else PURE,
            attrs={
                "layer_id": g.layer_id, "bank_id": "experts",
                "num_experts": g.num_experts, "top_k": g.top_k, "cache_enabled": cache_enabled,
            },
        ),
        Node(id=slots_id, op="builtin.get_item", inputs=(resolve_id,), type=slots_type, attrs={"index": 0}),
        Node(id=miss_id, op="builtin.get_item", inputs=(resolve_id,), type=miss_type, attrs={"index": 1}),
        Node(
            id=stage_id,
            op="mem.bank_stage_async",
            inputs=(
                (root_ids["cold_mapped_base"], miss_id, slots_id, root_ids["resident_base"])
                if cache_enabled
                else (root_ids["cold_mapped_base"], miss_id)
            ),
            type=tensor_type(DType.UINT8, (stage_bytes,)),
            effect=effect("read_write", "bank_stage"),
            attrs={
                "layer_id": g.layer_id, "bank_id": "experts",
                "stage_bytes": stage_bytes, "mode": stage_mode,
            },
        ),
    ]
    staged_weight_for: dict[str, str] = {}
    for comp_idx, gmm_node in enumerate(g.nodes):
        orig_wtype = node_map[gmm_node.inputs[1]].type
        wait_id = fresh_id(f"bank_wait_l{g.layer_id}_c{comp_idx}")
        if isinstance(orig_wtype, QuantizedTensorType):
            wait_type = QuantizedTensorType(
                orig_wtype.logical_dtype, orig_wtype.shape, orig_wtype.encoding, layout=_PLANAR_EXPERT_LAYOUT,
            )
            enc_attr = orig_wtype.encoding.to_data()
        else:
            wait_type = orig_wtype
            enc_attr = None
        emitted.append(Node(
            id=wait_id, op="mem.bank_wait",
            inputs=(stage_id, slots_id, root_ids["resident_base"], root_ids["cold_mapped_base"]),
            type=wait_type, effect=effect("read", "bank_stage"),
            attrs={
                "logical_shape": (g.num_experts, *g.component_shapes[comp_idx]),
                "logical_dtype": g.logical_dtype, "encoding": enc_attr,
                "component": comp_idx, "layer_id": g.layer_id, "bank_id": "experts",
            },
        ))
        staged_weight_for[gmm_node.id] = wait_id
    return emitted, staged_weight_for
