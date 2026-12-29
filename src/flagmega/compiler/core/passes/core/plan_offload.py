# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic compiler pass that lowers oversized MoE weights into tiered banks and mem.bank_* ops."""

from __future__ import annotations

import json
import struct
from collections import defaultdict
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path

from flagmega.errors import StageError
from flagmega.ir import DType, IRModule, Node, QuantizedTensorType, TensorType, tensor_type, verify_module
from flagmega.ir.bufferization.memory_pool import (
    ExpertBank,
    NVFP4ExpertLayout,
    TieredWeightBankLayout,
    nvfp4_bank,
)
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.core.model import Function, TupleType, effect
from flagmega.ir.core.node import PURE
from flagmega.ir.types.dim_expr import dim_variable_bounds, iter_dim_vars
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.quantized_type import StorageLayout

_PLANAR_EXPERT_LAYOUT = StorageLayout("planar_expert", alignment_bytes=128)
_RESERVE_FRACTION = 0.85


@dataclass(frozen=True)
class OffloadOptions:
    policy: str | None = None
    weight_budget_mib: int | None = None
    expert_profile: Path | None = None
    dynamic_expert_slots: int | None = None


@dataclass(frozen=True)
class _ExpertGroup:
    layer_id: int
    indices_id: str
    nodes: tuple[Node, ...]
    num_experts: int
    top_k: int
    component_shapes: tuple[tuple[int, int], ...]
    logical_dtype: str
    encoding: str | None


def _storage_bytes(value_type) -> int:
    if isinstance(value_type, QuantizedTensorType):
        if not all(axis.is_fixed for axis in value_type.shape):
            return 0
        dims = [axis.fixed_value for axis in value_type.shape]
        total = prod(dims)
        enc = value_type.encoding
        if enc.name == "nvfp4":
            rows = prod(dims[:-1])
            width = dims[-1]
            return rows * (width // 2 + width // 16) + 4
        blocks = (total + enc.block_elements - 1) // enc.block_elements
        return blocks * enc.block_bytes
    if isinstance(value_type, TensorType):
        if not all(axis.is_fixed for axis in value_type.shape):
            return 0
        dims = [axis.fixed_value for axis in value_type.shape]
        return prod(dims) * value_type.dtype.itemsize
    return 0


def _dense_storage_bytes(module: IRModule, expert_subgraph_ids: set[str]) -> int:
    weight_ids = {
        node.id for node in module.nodes
        if node.op in ("builtin.weight", "builtin.const_asset") and node.id not in expert_subgraph_ids
    }
    repacked_sources: set[str] = set()
    total = 0
    for node in module.nodes:
        if node.op == "tensors.repack" and node.id not in expert_subgraph_ids and any(
            inp in weight_ids for inp in node.inputs
        ):
            repacked_sources.update(node.inputs)
            if isinstance(node.type, TupleType):
                total += sum(_storage_bytes(field) for field in node.type.fields)
            else:
                total += _storage_bytes(node.type)
    for node in module.nodes:
        if node.id in weight_ids and node.id not in repacked_sources:
            total += _storage_bytes(node.type)
    return total


def _collect_ancestors(node_map: dict[str, Node], root_id: str, stop_ops: frozenset[str]) -> set[str]:
    visited: set[str] = set()
    stack = [root_id]
    while stack:
        current = stack.pop()
        if current in visited or current not in node_map:
            continue
        visited.add(current)
        node = node_map[current]
        if node.op in stop_ops:
            continue
        stack.extend(node.inputs)
    return visited


def _load_ranked_profile(
    path: Path, num_layers: int, num_experts: int, total_resident: int, *, preserve_rank: bool = False,
) -> tuple[tuple[int, ...], ...]:
    """Read a frequency-ranked expert profile (v1 binary .prof or JSON 2D counts)."""
    raw = Path(path).read_bytes()
    slots = num_layers * num_experts
    if raw[:1] in (b"[", b"{"):
        parsed = json.loads(raw.decode("utf-8"))
        rows = parsed["counts"] if isinstance(parsed, dict) else parsed
        counts = [[int(v) for v in row] for row in rows]
        if len(counts) != num_layers or any(len(row) != num_experts for row in counts):
            raise StageError(f"Expert profile shape does not match ({num_layers}, {num_experts}).")
        ranked_pairs = [
            (layer, expert)
            for _, layer, expert in sorted(
                ((counts[layer][expert], layer, expert)
                 for layer in range(num_layers) for expert in range(num_experts)),
                key=lambda item: (-item[0], item[1], item[2]),
            )
        ]
    else:
        header = struct.Struct("<5I")
        record = struct.Struct("<HH")
        if len(raw) < header.size:
            raise StageError(f"Unsupported expert profile format or size ({len(raw)} bytes): {path}")
        version, layers, experts, total_slots, entries = header.unpack_from(raw)
        records_end = header.size + entries * record.size
        if ((version, layers, experts, total_slots) != (1, num_layers, num_experts, slots)
                or entries > slots or len(raw) < records_end):
            raise StageError(f"Expert profile header or size does not match ({num_layers}x{num_experts}): {path}")
        ranked_pairs = list(record.iter_unpack(memoryview(raw)[header.size:records_end]))
        seen = set(ranked_pairs)
        if len(seen) != entries or any(layer >= layers or expert >= experts for layer, expert in ranked_pairs):
            raise StageError(f"Expert profile contains duplicate or out-of-range slots: {path}")
        if entries < total_resident:
            ranked_pairs.extend(
                (layer, expert) for layer in range(layers) for expert in range(experts)
                if (layer, expert) not in seen
            )
    selected: list[list[int]] = [[] for _ in range(num_layers)]
    for layer, expert in ranked_pairs[:total_resident]:
        selected[layer].append(expert)
    if preserve_rank:
        return tuple(tuple(row) for row in selected)
    return tuple(tuple(sorted(row)) for row in selected)


def _discover_expert_groups(module: IRModule, entry: Function) -> list[_ExpertGroup]:
    node_map = module.node_map
    by_indices: dict[str, list[Node]] = defaultdict(list)
    order: list[str] = []
    for node in function_nodes(module, entry):
        if node.op != "nn.grouped_matmul":
            continue
        weight_node = node_map[node.inputs[1]]
        if weight_node.op == "mem.bank_wait":
            continue  # Already offloaded.
        indices_id = node.inputs[2]
        if indices_id not in by_indices:
            order.append(indices_id)
        by_indices[indices_id].append(node)

    groups: list[_ExpertGroup] = []
    for layer_id, indices_id in enumerate(order):
        nodes = tuple(by_indices[indices_id])
        indices_type = tensor_of(node_map[indices_id].type)
        top_k = indices_type.shape[1].fixed_value
        if top_k is None:
            continue
        first_weight = node_map[nodes[0].inputs[1]].type
        if isinstance(first_weight, QuantizedTensorType):
            logical_dtype = first_weight.logical_dtype.value
            encoding: str | None = first_weight.encoding.name
        elif isinstance(first_weight, TensorType):
            logical_dtype = first_weight.dtype.value
            encoding = None
        else:
            continue
        num_experts = first_weight.shape[0].fixed_value
        if num_experts is None:
            continue
        shapes: list[tuple[int, int]] = []
        valid = True
        for node in nodes:
            wtype = node_map[node.inputs[1]].type
            w_enc = wtype.encoding.name if isinstance(wtype, QuantizedTensorType) else None
            if (w_enc != encoding or wtype.shape[0].fixed_value != num_experts
                    or wtype.shape[1].fixed_value is None or wtype.shape[2].fixed_value is None):
                valid = False
                break
            shapes.append((int(wtype.shape[1].fixed_value), int(wtype.shape[2].fixed_value)))
        if valid:
            groups.append(_ExpertGroup(
                layer_id=layer_id,
                indices_id=indices_id,
                nodes=nodes,
                num_experts=int(num_experts),
                top_k=int(top_k),
                component_shapes=tuple(shapes),
                logical_dtype=logical_dtype,
                encoding=encoding,
            ))
    return groups


def _stage_mode_for_module(module: IRModule, entry: Function) -> str:
    from flagmega.ir.bufferization.leaves import buffer_leaves
    from flagmega.ir.core.model import logical_type

    bounds = dim_variable_bounds(
        variable
        for node_id in entry.parameters
        for _, leaf, _ in buffer_leaves(node_id, module.node_map[node_id].type)
        for axis in logical_type(leaf).shape
        for variable in iter_dim_vars(axis)
    )
    tok = bounds.get("tokens")
    if tok is not None:
        low, high = tok
        if high <= 16:
            return "device_zero_copy"
        if low > 16:
            return "async_copy_stream"
    return "auto"


def _budget_bytes(options: OffloadOptions, target) -> int | None:
    if options.weight_budget_mib is not None:
        return int(options.weight_budget_mib) << 20
    hardware = getattr(target, "hardware", None)
    memory = getattr(hardware, "memory", None)
    capacity_gb = getattr(memory, "capacity_gb", None)
    if capacity_gb is not None and capacity_gb > 0:
        return int(capacity_gb * (1 << 30) * _RESERVE_FRACTION)
    return None


def _prune_dead_nodes(module: IRModule) -> IRModule:
    node_map = module.node_map
    live_ids: set[str] = set()
    for fn in module.functions:
        live_ids.update(fn.parameters)
        stack = list(fn.outputs)
        while stack:
            nid = stack.pop()
            if nid in live_ids or nid not in node_map:
                continue
            live_ids.add(nid)
            stack.extend(node_map[nid].inputs)
    new_nodes = tuple(node for node in module.nodes if node.id in live_ids)
    return replace(module, nodes=new_nodes)


def _build_bank_layouts(groups: list[_ExpertGroup], options: OffloadOptions, total_resident: int):
    first = groups[0]
    num_layers = len(groups)
    resident_ids: tuple[tuple[int, ...], ...] | None = None
    resident_count: int | None = None
    if options.expert_profile is not None:
        resident_ids = _load_ranked_profile(
            options.expert_profile, num_layers, first.num_experts, total_resident,
        )
    else:
        resident_count = total_resident // num_layers
    tiered = TieredWeightBankLayout(
        bank_id="experts", num_layers=num_layers, num_experts=first.num_experts, top_k=first.top_k,
        component_shapes=first.component_shapes, logical_dtype=first.logical_dtype,
        encoding=first.encoding, resident_count=resident_count, resident_ids=resident_ids,
    )
    expert_bank_obj: ExpertBank | None = None
    if (first.encoding == "nvfp4" and len(first.component_shapes) == 3
            and first.component_shapes[0] == first.component_shapes[1]
            and first.component_shapes[2] == (first.component_shapes[0][1], first.component_shapes[0][0])):
        inter, hidden = first.component_shapes[0]
        expert_bank_obj = nvfp4_bank(NVFP4ExpertLayout(
            num_layers=num_layers, num_experts=first.num_experts, top_k=first.top_k,
            hidden_dim=hidden, intermediate_dim=inter,
            resident_count=resident_count, resident_ids=resident_ids,
        ))
    return tiered, expert_bank_obj


def _ensure_bank_roots(module: IRModule, entry: Function, tiered: TieredWeightBankLayout,
                       expert_bank_obj: ExpertBank | None):
    root_specs = (
        (
            ("resident_base", "uint8", (max(128, tiered.resident_bytes),)),
            ("cold_mapped_base", "uint8", (max(128, tiered.cold_bytes),)),
            ("layer_desc", "int64", (tiered.num_layers, 18)),
            ("expert_offsets", "int64", (tiered.num_layers, tiered.num_experts, 2)),
        )
        if expert_bank_obj is None
        else tuple(
            (name, root.dtype, root.shape)
            for name, root in expert_bank_obj.roots.items()
            if name != "stage_base"
        )
    )
    existing_ids = set(module.node_map)
    root_nodes: list[Node] = []
    new_params = list(entry.parameters)
    root_ids: dict[str, str] = {}
    for root_name, dtype, shape in root_specs:
        if root_name in existing_ids:
            root_ids[root_name] = root_name
            continue
        root_nodes.append(Node(
            id=root_name,
            op="builtin.var",
            inputs=(),
            type=tensor_type(dtype, shape),
            attrs={"name": root_name},
            metadata={"tiered_bank_root": "experts"},
        ))
        new_params.append(root_name)
        existing_ids.add(root_name)
        root_ids[root_name] = root_name
    return root_nodes, new_params, existing_ids, root_ids


def _emit_group_bank_ops(g: _ExpertGroup, node_map: dict[str, Node], root_ids: dict[str, str],
                         fresh_id, *, stage_bytes: int, stage_mode: str, cache_enabled: bool):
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


def plan_offload(module: IRModule, target, options: OffloadOptions | None) -> IRModule:
    """Lower oversized MoE expert weight banks into TieredWeightBank + mem.bank_* IR ops."""
    if options is None or options.policy in (None, "none"):
        return module
    if "tiered_banks" in module.metadata:
        mode = _stage_mode_for_module(module, module.function_map[module.entry])
        nodes = tuple(
            replace(n, attrs={**n.attrs, "mode": mode})
            if n.op == "mem.bank_stage_async" and n.attrs.get("mode") != mode
            else n
            for n in module.nodes
        )
        return module if nodes == module.nodes else verify_module(replace(module, nodes=nodes))
    if "expert_bank" in module.metadata:
        return module

    entry = module.function_map[module.entry]
    groups = _discover_expert_groups(module, entry)
    if not groups:
        return module
    first = groups[0]
    if any(
        (g.num_experts, g.top_k, g.component_shapes, g.logical_dtype, g.encoding)
        != (first.num_experts, first.top_k, first.component_shapes, first.logical_dtype, first.encoding)
        for g in groups
    ):
        return module

    node_map = module.node_map
    expert_subgraph_ids: set[str] = set()
    for root_id in {node.inputs[1] for g in groups for node in g.nodes}:
        expert_subgraph_ids.update(_collect_ancestors(node_map, root_id, frozenset({"builtin.var"})))
    dense_bytes = _dense_storage_bytes(module, expert_subgraph_ids)
    num_layers = len(groups)
    slot_bytes = TieredWeightBankLayout(
        bank_id="experts", num_layers=num_layers, num_experts=first.num_experts, top_k=first.top_k,
        component_shapes=first.component_shapes, logical_dtype=first.logical_dtype,
        encoding=first.encoding, resident_count=0,
    ).slot_bytes
    total_expert_bytes = num_layers * first.num_experts * slot_bytes

    budget = _budget_bytes(options, target)
    if options.policy == "auto" and (budget is None or dense_bytes + total_expert_bytes <= budget):
        return module

    reserve_mib = int(module.metadata.get("host_q8_decode_reserve_mib") or 0)
    effective_budget = budget if budget is not None else max(0, dense_bytes + total_expert_bytes // 2)
    available = max(0, effective_budget - (reserve_mib << 20) - dense_bytes - first.top_k * slot_bytes)
    total_resident = min(num_layers * first.num_experts, available // slot_bytes)

    tiered, expert_bank_obj = _build_bank_layouts(groups, options, total_resident)
    root_nodes, new_params, existing_ids, root_ids = _ensure_bank_roots(module, entry, tiered, expert_bank_obj)

    def fresh_id(prefix: str) -> str:
        candidate, counter = prefix, 0
        while candidate in existing_ids:
            counter += 1
            candidate = f"{prefix}_{counter}"
        existing_ids.add(candidate)
        return candidate

    stage_mode = _stage_mode_for_module(module, entry)
    cache_enabled = bool(options.dynamic_expert_slots and options.dynamic_expert_slots > 0)
    first_node_by_group = {g.nodes[0].id: g for g in groups}
    component_nodes = {node.id for g in groups for node in g.nodes}
    staged_weight_for: dict[str, str] = {}
    ordered_nodes: list[Node] = list(root_nodes)

    stage_bytes = first.top_k * tiered.slot_bytes
    for node in module.nodes:
        if node.id in first_node_by_group:
            emitted, mapping = _emit_group_bank_ops(
                first_node_by_group[node.id], node_map, root_ids, fresh_id,
                stage_bytes=stage_bytes, stage_mode=stage_mode, cache_enabled=cache_enabled,
            )
            ordered_nodes.extend(emitted)
            staged_weight_for.update(mapping)
        if node.id in component_nodes:
            ordered_nodes.append(replace(
                node,
                inputs=(node.inputs[0], staged_weight_for[node.id], *node.inputs[2:]),
                metadata={**node.metadata, "tiered_bank": "experts"},
            ))
        else:
            ordered_nodes.append(node)

    new_entry = replace(entry, parameters=tuple(new_params))
    new_functions = tuple(new_entry if fn.name == entry.name else fn for fn in module.functions)

    new_metadata = dict(module.metadata)
    new_metadata["tiered_banks"] = {"experts": tiered.to_data()}
    if expert_bank_obj is not None:
        new_metadata["expert_bank"] = expert_bank_obj.to_data()
    if options.dynamic_expert_slots is not None:
        new_metadata["nvfp4_dynamic_slots"] = int(options.dynamic_expert_slots)
        if options.dynamic_expert_slots > 0 and options.expert_profile is not None:
            ranked = _load_ranked_profile(
                options.expert_profile, num_layers, first.num_experts, total_resident, preserve_rank=True,
            )
            slots = int(options.dynamic_expert_slots)
            new_metadata["nvfp4_cache_victims"] = tuple(tuple(reversed(row[-slots:])) for row in ranked)

    updated = replace(module, functions=new_functions, nodes=tuple(ordered_nodes), metadata=new_metadata)
    return verify_module(_prune_dead_nodes(updated))
