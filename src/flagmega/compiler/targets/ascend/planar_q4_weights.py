# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Repack readonly Ascend C220 Q4_0 weights into planar / FP16-code layouts."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from math import lcm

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
    tensor_type,
)
from flagmega.ir.core.builder import make_node
from flagmega.ir.formats.quantized import BLOCK_BYTES
from flagmega.ir.tir.kernels.kernel_definition import replace_kernel_callables, replace_kernel_dispatch
from flagmega.ir.tir.kernels.prim_function import PrimParameter, PrimParameterRole
from flagmega.ir.tir.memory.workspace_requirement import WorkspaceRequirement

_Q4_BLOCK_BYTES = BLOCK_BYTES["Q4_0"]
_Q4_FP16_BLOCK_BYTES = 34
_SUPPORTED_WEIGHT_PARAMS: dict[tuple[str, str], tuple[str | int, ...]] = {
    ("quantized_matmul", "c220_q4_vocab"): ("rhs",),
    ("quantized_matmul", "c220_q4_prepared_projection"): ("rhs",),
    ("quantized_matmul", "c220_q4_narrow"): ("rhs",),
    ("grouped_matmul", "c220_q4_0_gemv"): ("weights",),
    ("routed_bank_gate_up", "c220_q4_0_planar"): (1, 2),
    ("routed_bank_down", "c220_q4_0_planar"): (1,),
    ("q4_0_swiglu", "c220_q4_0_swiglu"): (1, 2),
}


def _fresh_id(base: str, occupied: set[str]) -> str:
    candidate, suffix = base, 1
    while candidate in occupied:
        candidate, suffix = f"{base}_{suffix}", suffix + 1
    occupied.add(candidate)
    return candidate


def _inline_f16_split_k(n: int, k: int, vector_cores: int) -> tuple[int, int] | None:
    """Choose a split-K FP16-code schedule for underfilled wide projections."""
    groups = k // 32
    if groups < 64:
        return None
    tiles, rem = divmod(n, 512)
    if not rem and 0 < tiles < vector_cores:
        wave_splits, split_rem = divmod(vector_cores, tiles)
        splits = wave_splits if (not split_rem and 3 <= wave_splits <= 12) else min(12, groups // 8)
        if tiles * splits >= vector_cores and (splits - 1) * (-(-groups // splits)) < groups:
            return 512, splits
    tiles, rem = divmod(n, 64)
    if not rem and 0 < tiles < vector_cores:
        wave_splits, split_rem = divmod(vector_cores, tiles)
        if not split_rem and 3 <= wave_splits <= 12 and (wave_splits - 1) * (-(-groups // wave_splits)) < groups:
            return 64, wave_splits
    return None


def _choose_3d_spec(family: str, variant: str, shape: tuple[int, ...], vector_cores: int):
    if variant != "c220_q4_0_planar":
        return ("matrix", None, False, 1) if variant == "c220_q4_0_gemv" else None
    _, rows, row_bytes = shape
    k = (row_bytes // _Q4_BLOCK_BYTES) * 32
    if family == "routed_bank_gate_up" and rows % 256 == 0 and k >= 64 and k % 64 == 0 and k <= 8192:
        base_tasks = 8 * (rows // 256)
        splits = lcm(vector_cores, base_tasks) // base_tasks
        if 1 < splits <= k // 64:
            return ("tiled_k_major", 256, False, splits)
    if (
        family == "routed_bank_down" and rows % 128 == 0 and k >= 128 and k % 128 == 0
        and k <= 8192 and (rows // 128) * 8 >= vector_cores
    ):
        return ("tiled_k_major", 128, False, 8)
    if rows % 64 == 0 and k >= 128 and k % 128 == 0:
        return ("tiled_k_major", 64, False, 1)
    return ("matrix", None, False, 1)


def _choose_planar_spec(
    family: str, variant: str, shape: tuple[int, ...], vector_cores: int,
) -> tuple[str, int | None, bool, int] | None:
    """Return ``(layout, tile_n, fp16_codes, split_factor)`` for a constant weight."""
    if len(shape) == 3:
        return _choose_3d_spec(family, variant, shape, vector_cores)
    if len(shape) != 2:
        return None
    n, row_bytes = shape
    k = (row_bytes // _Q4_BLOCK_BYTES) * 32
    if k <= 0 or k % 32 != 0:
        return None
    if variant == "c220_q4_narrow":
        return ("matrix", None, False, 1)
    if variant == "c220_q4_0_swiglu":
        if n % 64 != 0 or k < 64 or k % 64 != 0:
            return ("matrix", None, False, 1)
        tiles = n // 64
        splits = vector_cores // (2 * tiles)
        if 1 < splits <= k // 32:
            return ("tiled_k_major", 64, True, splits)
        return ("tiled_k_major", 64, True, 1)
    if variant == "c220_q4_vocab" and n >= 65536 and n % 512 == 0:
        return ("tiled_k_major", 512, True, 1)
    if variant not in ("c220_q4_vocab", "c220_q4_prepared_projection"):
        return None
    if (split_geom := _inline_f16_split_k(n, k, vector_cores)) is not None:
        return ("tiled_k_major", split_geom[0], True, split_geom[1])
    wide_min_tasks = (2 * vector_cores + 2) // 3
    for tile_n in (256, 128, 64):
        if n % tile_n == 0 and n // tile_n >= wide_min_tasks:
            return ("tiled_k_major", tile_n, False, 1)
    return ("matrix", None, False, 1)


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


def _fp16_code_type(value_type):
    if isinstance(value_type, TupleType):
        return TupleType(tuple(_fp16_code_type(field) for field in value_type.fields))
    tensor = logical_type(value_type)
    blocks = tensor.shape[-1].fixed_value // _Q4_BLOCK_BYTES
    updated = tensor_type(DType.UINT8, (*tensor.shape[:-1], blocks * _Q4_FP16_BLOCK_BYTES))
    return replace(value_type, tensor=updated) if isinstance(value_type, DistributedType) else updated


def _replace_input_distribution(parameters, index: int, new_type):
    if "distribution" not in parameters:
        return parameters
    distribution = parameters["distribution"]
    input_types = list(distribution["input_types"])
    input_types[index] = new_type
    return {**parameters, "distribution": {**distribution, "input_types": tuple(input_types)}}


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
    module: IRModule, value_id: str, expected_rank: int, formal_map, users,
    protected: set[str], allowed_consumers: set[tuple[str, int]],
    leaves: set[str], traced: set[str], visited: set[str],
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
        traced.add(value_id)
        _, index, call_nodes = formal_map[value_id]
        allowed_consumers.update((call.id, index) for call in call_nodes)
        return all(
            _trace_constant_leaves(
                module, call.inputs[index], expected_rank, formal_map, users,
                protected, allowed_consumers, leaves, traced, visited,
            )
            for call in call_nodes
        )
    definition = get_definition(node.op)
    is_leaf = node.op == "builtin.const_asset" or (definition.constant_source and not node.inputs)
    if not is_leaf or any(use not in allowed_consumers for use in users[value_id]):
        return False
    leaves.add(value_id)
    traced.add(value_id)
    return True


def _repack_options(layout: str, tile_n: int | None, fp16_codes: bool) -> dict[str, object]:
    return {
        "layout": layout,
        **({"tile_n": tile_n} if layout == "tiled_k_major" else {}),
        **({"fp16_codes": True} if fp16_codes else {}),
    }


def _planar_metadata(layout: str, tile_n: int | None, fp16_codes: bool, split_factor: int = 1) -> dict[str, object]:
    return {
        "planar_q4_0_layout": layout,
        **({"planar_q4_0_tile_n": tile_n} if tile_n else {}),
        **({"planar_q4_0_fp16_codes": True} if fp16_codes else {}),
        **({"planar_q4_0_split_k": split_factor} if split_factor > 1 else {}),
    }


def _resolve_param_indices(function, specs: tuple[str | int, ...]) -> tuple[int, ...] | None:
    params = function.runtime_parameters
    indices = [
        item if isinstance(item, int) and 0 <= item < len(params)
        else next((i for i, p in enumerate(params) if p.name == item), None)
        for item in specs
    ]
    return None if any(i is None for i in indices) else tuple(indices)


def _find_candidate_callables(module: IRModule, vector_cores: int):
    candidates: dict[str, tuple[tuple[int, ...], int, tuple[str, int | None, bool, int], tuple[int, ...]]] = {}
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
        first_shape = None
        for param_index in param_indices:
            shape = _is_packable_q4_type(function.runtime_parameters[param_index].type, expected_rank)
            spec = None if shape is None else _choose_planar_spec(mk.family, mk.variant, shape, vector_cores)
            if spec is None:
                specs.clear()
                break
            if first_shape is None:
                first_shape = shape
            specs.append(spec)
        if specs and len(set(specs)) == 1 and first_shape is not None:
            candidates[name] = (param_indices, expected_rank, specs[0], first_shape)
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
    accepted: dict[str, tuple[tuple[int, ...], tuple[str, int | None, bool, int], tuple[int, ...]]] = {}
    leaf_specs: dict[str, tuple[str, int | None, bool]] = {}
    leaf_uses: dict[str, set[tuple[str, int]]] = defaultdict(set)
    fp16_nodes: set[str] = set()
    for callee, (param_indices, expected_rank, spec, shape) in candidates.items():
        call_nodes = calls_by_callee.get(callee)
        if not call_nodes:
            continue
        allowed: set[tuple[str, int]] = set()
        roots: list[str] = []
        wrappers: set[str] = set()
        for call in call_nodes:
            for param_index in param_indices:
                arg_id = call.inputs[param_index]
                arg_node = module.node_map[arg_id]
                if arg_node.op == "builtin.tuple" and len(arg_node.inputs) == 1:
                    allowed.add((arg_node.id, 0))
                    roots.append(arg_node.inputs[0])
                    wrappers.add(arg_node.id)
                else:
                    allowed.add((call.id, param_index))
                    roots.append(arg_id)
        leaves: set[str] = set()
        traced: set[str] = set()
        visited: set[str] = set()
        ok = all(
            _trace_constant_leaves(
                module, root_id, expected_rank, formal_map, users,
                protected, allowed, leaves, traced, visited,
            )
            for root_id in roots
        )
        storage_spec = spec[:3]
        if not ok or not leaves or any(leaf in leaf_specs and leaf_specs[leaf] != storage_spec for leaf in leaves):
            continue
        accepted[callee] = (param_indices, spec, shape)
        for leaf in leaves:
            leaf_specs[leaf] = storage_spec
            leaf_uses[leaf].update(use for use in users[leaf] if use in allowed)
        if storage_spec[2]:
            fp16_nodes.update(traced)
            fp16_nodes.update(wrappers)
    return accepted, leaf_specs, leaf_uses, fp16_nodes


def _repack_recipe_output(
    recipe: ConstantRecipe, output_id: str, layout: str, tile_n: int | None, fp16_codes: bool,
) -> ConstantRecipe:
    opts = _repack_options(layout, tile_n, fp16_codes)
    meta = _planar_metadata(layout, tile_n, fp16_codes)
    occupied = {node.id for node in recipe.nodes}
    out_node = recipe.node_map[output_id]
    new_nodes = []
    if out_node.op == "distributed.sharded_view" and len(out_node.inputs) == 1:
        source_id = out_node.inputs[0]
        repack = make_node(
            _fresh_id(f"{source_id}.planar_q4", occupied), "tensors.repack", (recipe.node_map[source_id],),
            attrs={"transform": "q4_0_planar", "options": opts}, metadata=meta,
        )
        for node in recipe.nodes:
            if node.id == output_id:
                new_type = _fp16_code_type(node.type) if fp16_codes else node.type
                new_attrs = {**node.attrs, "new_type": new_type} if fp16_codes else node.attrs
                new_nodes.append(replace(
                    node, inputs=(repack.id,), type=new_type, attrs=new_attrs, metadata={**node.metadata, **meta},
                ))
            else:
                new_nodes.append(node)
                if node.id == source_id:
                    new_nodes.append(repack)
        return ConstantRecipe(recipe.id, tuple(new_nodes), recipe.outputs)

    raw_id = _fresh_id(f"{output_id}.raw_q4", occupied)
    renamed_out = replace(out_node, id=raw_id)
    repack = make_node(
        output_id, "tensors.repack", (renamed_out,), attrs={"transform": "q4_0_planar", "options": opts}, metadata=meta,
    )
    for node in recipe.nodes:
        if node.id == output_id:
            new_nodes.extend((renamed_out, repack))
        else:
            inputs = tuple(raw_id if inp == output_id else inp for inp in node.inputs)
            new_nodes.append(replace(node, inputs=inputs) if inputs != node.inputs else node)
    return ConstantRecipe(recipe.id, tuple(new_nodes), recipe.outputs)


def _rewrite_frozen_recipes(module: IRModule, leaf_specs, fp16_nodes: set[str]):
    recipe_edits: dict[str, list[tuple[str, str, int | None, bool]]] = defaultdict(list)
    for leaf_id, (layout, tile_n, fp16_codes) in leaf_specs.items():
        asset = module.node_map[leaf_id]
        if asset.op == "builtin.const_asset":
            recipe_edits[str(asset.attrs["recipe"])].append((str(asset.attrs["output"]), layout, tile_n, fp16_codes))
    recipes = []
    for recipe in module.constant_recipes:
        updated = recipe
        for output_id, layout, tile_n, fp16_codes in recipe_edits.get(recipe.id, ()):
            updated = _repack_recipe_output(updated, output_id, layout, tile_n, fp16_codes)
        recipes.append(updated)
    nodes = tuple(
        replace(
            node,
            type=_fp16_code_type(node.type) if node.id in fp16_nodes else node.type,
            metadata=(
                {**node.metadata, **_planar_metadata(*leaf_specs[node.id])}
                if node.id in leaf_specs else node.metadata
            ),
        ) if (node.id in leaf_specs or node.id in fp16_nodes) else node
        for node in module.nodes
    )
    return nodes, tuple(recipes)


def _insert_open_planar_repacks(module: IRModule, leaf_specs, leaf_uses, fp16_nodes: set[str]):
    occupied = set(module.node_map)
    nmap = module.node_map
    emitted_after: dict[str, list] = defaultdict(list)
    redirects: dict[tuple[str, int], str] = {}
    for leaf_id, (layout, tile_n, fp16_codes) in leaf_specs.items():
        leaf = nmap[leaf_id]
        repack = make_node(
            _fresh_id(f"{leaf_id}.planar_q4", occupied),
            "tensors.repack",
            (leaf,),
            attrs={"transform": "q4_0_planar", "options": _repack_options(layout, tile_n, fp16_codes)},
            metadata=_planar_metadata(layout, tile_n, fp16_codes),
        )
        emitted_after[leaf_id].append(repack)
        for use in leaf_uses[leaf_id]:
            redirects[use] = repack.id
    nodes = []
    for node in module.nodes:
        inputs = tuple(redirects.get((node.id, idx), operand) for idx, operand in enumerate(node.inputs))
        new_type = _fp16_code_type(node.type) if node.id in fp16_nodes and node.id not in leaf_specs else node.type
        if inputs != node.inputs or new_type != node.type:
            nodes.append(replace(node, inputs=inputs, type=new_type))
        else:
            nodes.append(node)
        nodes.extend(emitted_after.get(node.id, ()))
    return tuple(nodes)


def _extra_workspace(family: str, variant: str, shape: tuple[int, ...], tile_n: int | None, split: int):
    if split <= 1 or tile_n is None:
        return None
    rows = shape[-2]
    specs = {
        ("quantized_matmul", "c220_q4_vocab"): ("split_k_partials", (rows // tile_n, split, tile_n)),
        ("quantized_matmul", "c220_q4_prepared_projection"): ("split_k_partials", (rows // tile_n, split, tile_n)),
        ("q4_0_swiglu", "c220_q4_0_swiglu"): ("swiglu_partials", (2, split, rows)),
        ("routed_bank_gate_up", "c220_q4_0_planar"): ("routed_partials", (2, split, 8, rows)),
        ("routed_bank_down", "c220_q4_0_planar"): ("routed_partials", (rows // tile_n, split, tile_n)),
    }
    entry = specs.get((family, variant))
    return (
        None if entry is None
        else WorkspaceRequirement(entry[0], tensor_type(DType.FLOAT32, entry[1]), "workspace", 256)
    )


def canonicalize_ascend_planar_q4_weights(module: IRModule, *, vector_cores: int) -> IRModule:
    """Repack readonly Ascend C220 Q4_0 weights to planar/FP16-code layout and record it."""
    candidates = _find_candidate_callables(module, vector_cores)
    if not candidates:
        return module
    accepted, leaf_specs, leaf_uses, fp16_nodes = _resolve_accepted_leaves(module, candidates)
    if not accepted:
        return module
    if constant_phase(module) == ConstantPhase.FROZEN:
        new_nodes, new_recipes = _rewrite_frozen_recipes(module, leaf_specs, fp16_nodes)
    else:
        new_nodes = _insert_open_planar_repacks(module, leaf_specs, leaf_uses, fp16_nodes)
        new_recipes = module.constant_recipes
    definitions = dict(module.kernel_callable_map)
    for callee, (param_indices, (layout, tile_n, fp16_codes, split_factor), shape) in accepted.items():
        function = definitions[callee]
        dispatch = kernel_dispatch_of(function)
        mk = dispatch.microkernel
        params = {**mk.parameters, **_planar_metadata(layout, tile_n, fp16_codes, split_factor)}
        semantic_params = dict(dispatch.semantic_parameters)
        fn_parameters = list(function.parameters)
        if fp16_codes:
            updated_types: dict[str, object] = {}
            for param_index in param_indices:
                rparam = function.runtime_parameters[param_index]
                new_type = _fp16_code_type(rparam.type)
                updated_types[rparam.name] = new_type
                params = _replace_input_distribution(params, param_index, new_type)
                semantic_params = _replace_input_distribution(semantic_params, param_index, new_type)
            fn_parameters = [replace(p, type=updated_types.get(p.name, p.type)) for p in fn_parameters]
        workspaces = dispatch.workspaces
        extra_ws = _extra_workspace(mk.family, mk.variant, shape, tile_n, split_factor)
        if extra_ws is not None and all(ws.name != extra_ws.name for ws in workspaces):
            workspaces = (*workspaces, extra_ws)
            fn_parameters.append(PrimParameter(extra_ws.name, extra_ws.type, PrimParameterRole.WORKSPACE,
                                               memory_space=extra_ws.memory_space))
            params["workspaces"] = (*params.get("workspaces", ()), extra_ws.to_data())
        updated_dispatch = replace(dispatch, workspaces=workspaces, semantic_parameters=semantic_params,
                                   microkernel=replace(mk, parameters=params))
        definitions[callee] = replace_kernel_dispatch(function, updated_dispatch, parameters=tuple(fn_parameters))
    return replace_kernel_callables(module, tuple(definitions.values()), nodes=new_nodes, constant_recipes=new_recipes)


__all__ = ["canonicalize_ascend_planar_q4_weights"]
