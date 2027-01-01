# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Repack readonly Ascend C220 Q4_0 weights into planar layouts."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from flagmega.compiler.core.passes.core.constants import ConstantPhase, constant_phase
from flagmega.ir import (
    SBP,
    ConstantRecipe,
    DistributedType,
    DType,
    IRModule,
    TensorLayout,
    TensorType,
    TupleType,
    get_definition,
    kernel_dispatch_of,
    logical_type,
)
from flagmega.ir.core.builder import make_node
from flagmega.ir.formats.quantized import BLOCK_BYTES
from flagmega.ir.tir.kernels.kernel_definition import replace_kernel_callables, replace_kernel_dispatch

_Q4_BLOCK_BYTES = BLOCK_BYTES["Q4_0"]
_SUPPORTED_WEIGHT_PARAMS: dict[tuple[str, str], tuple[str | int, ...]] = {
    ("quantized_matmul", "c220_q4_vocab"): ("rhs",),
    ("quantized_matmul", "c220_q4_prepared_projection"): ("rhs",),
    ("quantized_matmul", "c220_q4_narrow"): ("rhs",),
    ("grouped_matmul", "c220_q4_0_gemv"): ("weights",),
    ("routed_bank_gate_up", "c220_q4_0_planar"): (1, 2),
    ("routed_bank_down", "c220_q4_0_planar"): (1,),
}


def _fresh_id(base: str, occupied: set[str]) -> str:
    candidate, suffix = base, 1
    while candidate in occupied:
        candidate, suffix = f"{base}_{suffix}", suffix + 1
    occupied.add(candidate)
    return candidate


def _choose_planar_spec(variant: str, shape: tuple[int, ...], vector_cores: int) -> tuple[str, int | None] | None:
    if len(shape) == 3:
        if variant == "c220_q4_0_planar":
            _, rows, row_bytes = shape
            k = (row_bytes // _Q4_BLOCK_BYTES) * 32
            if rows % 64 == 0 and k >= 128 and k % 128 == 0:
                return ("tiled_k_major", 64)
            return ("matrix", None)
        return ("matrix", None) if variant == "c220_q4_0_gemv" else None
    if len(shape) != 2:
        return None
    n, row_bytes = shape
    k = (row_bytes // _Q4_BLOCK_BYTES) * 32
    if k <= 0 or k % 32 != 0:
        return None
    if variant == "c220_q4_narrow":
        return ("matrix", None)
    if variant == "c220_q4_vocab" and n >= 65536 and n % 512 == 0:
        return ("tiled_k_major", 512)
    if variant in ("c220_q4_vocab", "c220_q4_prepared_projection"):
        wide_min_tasks = (2 * vector_cores + 2) // 3
        for tile_n in (256, 128, 64):
            if n % tile_n == 0 and n // tile_n >= wide_min_tasks:
                return ("tiled_k_major", tile_n)
        return ("matrix", None)
    return None


def _is_packable_q4_type(value_type, expected_rank: int) -> tuple[int, ...] | None:
    if isinstance(value_type, TupleType):
        if len(value_type.fields) != 1:
            return None
        value_type = value_type.fields[0]
    if isinstance(value_type, DistributedType) and (
        value_type.partial is not None or any(p != SBP.broadcast() for p in value_type.axis_policies)
    ):
        return None
    tensor = logical_type(value_type)
    if (
        not isinstance(tensor, TensorType)
        or tensor.dtype != DType.UINT8
        or tensor.rank != expected_rank
        or tensor.layout != TensorLayout()
        or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in tensor.shape)
        or tensor.shape[-1].fixed_value % _Q4_BLOCK_BYTES
    ):
        return None
    return tuple(dim.fixed_value for dim in tensor.shape)


def _index_call_graph(module: IRModule):
    callers: dict[str, list] = defaultdict(list)
    region_names = set()
    users: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for node in module.nodes:
        for idx, operand in enumerate(node.inputs):
            users[operand].append((node.id, idx))
        if node.op in {"builtin.call", "tir.call"} and node.attrs["callee"] in module.function_map:
            callers[node.attrs["callee"]].append(node)
        elif node.op == "control.for":
            region_names.add(node.attrs["callee"])
    formal_map = {
        param_id: (function.name, idx, tuple(callers[function.name]))
        for function in module.functions
        if function.name != module.entry and function.name not in region_names and callers[function.name]
        for idx, param_id in enumerate(function.parameters)
    }
    return formal_map, users


def _trace_constant_leaves(
    module: IRModule,
    value_id: str,
    expected_rank: int,
    formal_map,
    users,
    protected: set[str],
    allowed_consumers: set[tuple[str, int]],
    leaves: set[str],
    visited: set[str],
) -> bool:
    if value_id in visited:
        return True
    visited.add(value_id)
    if value_id in protected:
        return False
    node = module.node_map[value_id]
    if _is_packable_q4_type(node.type, expected_rank) is None or node.metadata.get("planar_q4_0_layout") is not None:
        return False
    if value_id in formal_map:
        if any(use not in allowed_consumers for use in users[value_id]):
            return False
        _, index, call_nodes = formal_map[value_id]
        allowed_consumers.update((call.id, index) for call in call_nodes)
        return all(
            _trace_constant_leaves(
                module, call.inputs[index], expected_rank, formal_map, users,
                protected, allowed_consumers, leaves, visited,
            )
            for call in call_nodes
        )
    definition = get_definition(node.op)
    is_leaf = node.op == "builtin.const_asset" or (definition.constant_source and not node.inputs)
    if not is_leaf or any(use not in allowed_consumers for use in users[value_id]):
        return False
    leaves.add(value_id)
    return True


def _planar_metadata(layout: str, tile_n: int | None) -> dict[str, object]:
    return {"planar_q4_0_layout": layout, **({"planar_q4_0_tile_n": tile_n} if tile_n else {})}


def _resolve_param_indices(function, specs: tuple[str | int, ...]) -> tuple[int, ...] | None:
    indices: list[int] = []
    for item in specs:
        if isinstance(item, int):
            if not (0 <= item < len(function.runtime_parameters)):
                return None
            indices.append(item)
        else:
            idx = next((i for i, p in enumerate(function.runtime_parameters) if p.name == item), None)
            if idx is None:
                return None
            indices.append(idx)
    return tuple(indices)


def _find_candidate_callables(module: IRModule, vector_cores: int):
    candidates: dict[str, tuple[tuple[int, ...], int, tuple[str, int | None]]] = {}
    for name, function in module.kernel_callable_map.items():
        dispatch = kernel_dispatch_of(function)
        if dispatch is None or dispatch.microkernel is None:
            continue
        mk = dispatch.microkernel
        param_specs = _SUPPORTED_WEIGHT_PARAMS.get((mk.family, mk.variant))
        if param_specs is None or mk.parameters.get("planar_q4_0_layout") is not None:
            continue
        param_indices = _resolve_param_indices(function, param_specs)
        if param_indices is None:
            continue
        expected_rank = 3 if mk.family in {"grouped_matmul", "routed_bank_gate_up", "routed_bank_down"} else 2
        specs = []
        for param_index in param_indices:
            shape = _is_packable_q4_type(function.runtime_parameters[param_index].type, expected_rank)
            spec = None if shape is None else _choose_planar_spec(mk.variant, shape, vector_cores)
            if spec is None:
                specs.clear()
                break
            specs.append(spec)
        if specs and len(set(specs)) == 1:
            candidates[name] = (param_indices, expected_rank, specs[0])
    return candidates


def _resolve_accepted_leaves(module: IRModule, candidates):
    calls_by_callee: dict[str, list] = defaultdict(list)
    for node in module.nodes:
        if node.op == "tir.call" and node.attrs["callee"] in candidates:
            calls_by_callee[node.attrs["callee"]].append(node)
    formal_map, users = _index_call_graph(module)
    protected = {
        *(nid for fn in module.functions for nid in fn.outputs),
        *module.function_map[module.entry].parameters,
    }
    accepted: dict[str, tuple[str, int | None]] = {}
    leaf_specs: dict[str, tuple[str, int | None]] = {}
    leaf_uses: dict[str, set[tuple[str, int]]] = defaultdict(set)
    for callee, (param_indices, expected_rank, spec) in candidates.items():
        call_nodes = calls_by_callee.get(callee)
        if not call_nodes:
            continue
        allowed: set[tuple[str, int]] = set()
        roots: list[str] = []
        for call in call_nodes:
            for param_index in param_indices:
                arg_id = call.inputs[param_index]
                arg_node = module.node_map[arg_id]
                if arg_node.op == "builtin.tuple" and len(arg_node.inputs) == 1:
                    allowed.add((arg_node.id, 0))
                    roots.append(arg_node.inputs[0])
                else:
                    allowed.add((call.id, param_index))
                    roots.append(arg_id)
        leaves: set[str] = set()
        visited: set[str] = set()
        ok = all(
            _trace_constant_leaves(
                module, root_id, expected_rank, formal_map, users,
                protected, allowed, leaves, visited,
            )
            for root_id in roots
        )
        if not ok or not leaves or any(leaf in leaf_specs and leaf_specs[leaf] != spec for leaf in leaves):
            continue
        accepted[callee] = spec
        for leaf in leaves:
            leaf_specs[leaf] = spec
            leaf_uses[leaf].update(use for use in users[leaf] if use in allowed)
    return accepted, leaf_specs, leaf_uses


def _repack_recipe_output(recipe: ConstantRecipe, output_id: str, layout: str, tile_n: int | None) -> ConstantRecipe:
    opts = {"layout": layout, "tile_n": tile_n} if layout == "tiled_k_major" else {"layout": layout}
    meta = _planar_metadata(layout, tile_n)
    occupied = {node.id for node in recipe.nodes}
    out_node = recipe.node_map[output_id]
    new_nodes = []
    if out_node.op == "distributed.sharded_view" and len(out_node.inputs) == 1:
        source_id = out_node.inputs[0]
        repack = make_node(
            _fresh_id(f"{source_id}.planar_q4", occupied),
            "tensors.repack",
            (recipe.node_map[source_id],),
            attrs={"transform": "q4_0_planar", "options": opts},
            metadata=meta,
        )
        for node in recipe.nodes:
            if node.id == output_id:
                new_nodes.append(replace(node, inputs=(repack.id,), metadata={**node.metadata, **meta}))
            else:
                new_nodes.append(node)
                if node.id == source_id:
                    new_nodes.append(repack)
        return ConstantRecipe(recipe.id, tuple(new_nodes), recipe.outputs)

    raw_id = _fresh_id(f"{output_id}.raw_q4", occupied)
    renamed_out = replace(out_node, id=raw_id)
    repack = make_node(
        output_id,
        "tensors.repack",
        (renamed_out,),
        attrs={"transform": "q4_0_planar", "options": opts},
        metadata=meta,
    )
    for node in recipe.nodes:
        if node.id == output_id:
            new_nodes.extend((renamed_out, repack))
        else:
            inputs = tuple(raw_id if inp == output_id else inp for inp in node.inputs)
            new_nodes.append(replace(node, inputs=inputs) if inputs != node.inputs else node)
    return ConstantRecipe(recipe.id, tuple(new_nodes), recipe.outputs)


def _rewrite_frozen_recipes(module: IRModule, leaf_specs):
    recipe_edits: dict[str, list[tuple[str, str, int | None]]] = defaultdict(list)
    for leaf_id, (layout, tile_n) in leaf_specs.items():
        asset = module.node_map[leaf_id]
        if asset.op == "builtin.const_asset":
            recipe_edits[str(asset.attrs["recipe"])].append((str(asset.attrs["output"]), layout, tile_n))
    recipes = []
    for recipe in module.constant_recipes:
        updated = recipe
        for output_id, layout, tile_n in recipe_edits.get(recipe.id, ()):
            updated = _repack_recipe_output(updated, output_id, layout, tile_n)
        recipes.append(updated)
    nodes = tuple(
        replace(node, metadata={**node.metadata, **_planar_metadata(*leaf_specs[node.id])})
        if node.id in leaf_specs
        else node
        for node in module.nodes
    )
    return nodes, tuple(recipes)


def _insert_open_planar_repacks(module: IRModule, leaf_specs, leaf_uses):
    occupied = set(module.node_map)
    nmap = module.node_map
    emitted_after: dict[str, list] = defaultdict(list)
    redirects: dict[tuple[str, int], str] = {}
    for leaf_id, (layout, tile_n) in leaf_specs.items():
        leaf = nmap[leaf_id]
        opts = {"layout": layout, "tile_n": tile_n} if layout == "tiled_k_major" else {"layout": layout}
        repack = make_node(
            _fresh_id(f"{leaf_id}.planar_q4", occupied),
            "tensors.repack",
            (leaf,),
            attrs={"transform": "q4_0_planar", "options": opts},
            metadata=_planar_metadata(layout, tile_n),
        )
        emitted_after[leaf_id].append(repack)
        for use in leaf_uses[leaf_id]:
            redirects[use] = repack.id
    nodes = []
    for node in module.nodes:
        inputs = tuple(redirects.get((node.id, idx), operand) for idx, operand in enumerate(node.inputs))
        nodes.append(replace(node, inputs=inputs) if inputs != node.inputs else node)
        nodes.extend(emitted_after.get(node.id, ()))
    return tuple(nodes)


def canonicalize_ascend_planar_q4_weights(module: IRModule, *, vector_cores: int) -> IRModule:
    """Repack readonly Ascend C220 Q4_0 weights to planar layout and record it on callables."""
    candidates = _find_candidate_callables(module, vector_cores)
    if not candidates:
        return module
    accepted, leaf_specs, leaf_uses = _resolve_accepted_leaves(module, candidates)
    if not accepted:
        return module
    if constant_phase(module) == ConstantPhase.FROZEN:
        new_nodes, new_recipes = _rewrite_frozen_recipes(module, leaf_specs)
    else:
        new_nodes, new_recipes = _insert_open_planar_repacks(module, leaf_specs, leaf_uses), module.constant_recipes
    definitions = dict(module.kernel_callable_map)
    for callee, (layout, tile_n) in accepted.items():
        function = definitions[callee]
        dispatch = kernel_dispatch_of(function)
        params = {**dispatch.microkernel.parameters, **_planar_metadata(layout, tile_n)}
        updated = replace(dispatch, microkernel=replace(dispatch.microkernel, parameters=params))
        definitions[callee] = replace_kernel_dispatch(function, updated)
    return replace_kernel_callables(
        module, tuple(definitions.values()), nodes=new_nodes, constant_recipes=new_recipes,
    )


__all__ = ["canonicalize_ascend_planar_q4_weights"]
