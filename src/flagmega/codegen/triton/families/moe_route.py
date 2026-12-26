# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Match expert routing and emit the typed routing call ABI."""

from collections.abc import Mapping

from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.codegen.triton.layout.reduction_domain import local_reduction_domain
from flagmega.codegen.triton.layout.single_owner import corex_g32_diagnostic, corex_staged_routing_recipe
from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape, _tensor_type
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir import Node, NoneType, TupleType
from flagmega.ir.ops.nn.moe.group_routes import group_layout
from flagmega.ir.ops.nn.moe.router_staged_topk import RouterStagedTopK
from flagmega.ir.ops.nn.moe.staged_routing import StagedRouting
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.ir.types.distributed_inference import tensor_of


class StagedRoutingCandidateProvider:
    op_names = frozenset({"nn.staged_routing", "nn.router_staged_topk"})

    def propose(self, node, context):
        from flagmega.codegen.triton.candidates.core import TritonCandidateProposal

        if node.op == "nn.router_staged_topk":
            implementations = context.implementations("staged_routing", indexing="local", fused_projection=True)
            # An explicit opt-in can replay the original single-launch schedule.
            # New router invocations publish logits through the stream boundary.
            replay_legacy = context.module.metadata.get("router_topk_fusion") is True
            vector_cores = getattr(context.target.capability, "vector_core_num", 0)
            weights = tensor_of(context.module.node_map[node.inputs[1]].type)
            width, hidden = (dim.fixed_value for dim in weights.shape)
            candidates = tuple(context.configure_implementation(
                implementation, semantic_parameters=(
                    {"task_mapping": TaskLaunchRecipe(
                        int(implementation.parameters["elements_per_program"]),
                        int(implementation.parameters["router_tile_n"]), "ordinary").to_data()}
                    if replay_legacy else {"router_stream_ordered": True}))
                for implementation in implementations
                if (width, hidden) == (implementation.parameters["elements_per_program"],
                                       implementation.parameters["router_k"])
                and int(implementation.parameters["elements_per_program"])
                // int(implementation.parameters["router_tile_n"]) <= vector_cores)
            if not candidates:
                raise CodegenError("Fused router requires a complete single-wave Ascend vector launch.")
            return TritonCandidateProposal(candidates, candidates[0].id)
        if node.attrs.get("arithmetic", "standard") in {"tanh_scaled_reciprocal", "exp_grouped_reciprocal"}:
            capability = getattr(getattr(context.target, "machine", None), "capability", None)
            if (getattr(context.target, "codegen_platform", None) != "nvidia"
                    or getattr(capability, "warp_size", None) != 32):
                raise CodegenError("StagedRouting arithmetic requires the CUDA 32-lane numerical contract.")
        source = context.module.node_map[node.inputs[0]]
        value_type = tensor_of(source.type)
        extent = value_type.shape[-1].fixed_value
        mesh = effective_execution_mesh(context.module, node)
        dynamic = mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC
        single_row = all(dim.is_fixed and dim.fixed_value == 1 for dim in value_type.shape[:-1])
        warp = dynamic and single_row and node.attrs.get("arithmetic", "standard") == "standard"
        mapping = {"task_mapping": TaskLaunchRecipe(1, 1, "ordinary").to_data()} if dynamic and single_row else {}
        verify_rows = (
            value_type.rank == 2 and is_bounded_rows(value_type.shape[0], max_rows=MAX_SMALL_T)
            and getattr(context.target, "codegen_architecture", None) == "sm120"
            and context.module.metadata.get(BINDING_KEY, {}).get("role") == SPECULATIVE_VERIFY_ROLE
        )
        if dynamic and value_type.rank == 2 and (not value_type.shape[0].is_fixed or verify_rows):
            mapping = {"task_mapping": TaskLaunchRecipe(value_type.shape[0], 1, "ordinary").to_data()}
            if verify_rows:
                mapping["verify_row_task"] = True
                if context.module.metadata.get("sm120_decode_tuning"):
                    mapping["reuse_unbiased_score"] = True
        elif (getattr(context.target, "codegen_platform", None) == "amd"
                and dynamic and not single_row and all(dim.is_fixed for dim in value_type.shape[:-1])):
            # A prefill chunk routes its token rows as independent tasks, two per CTA.
            from math import prod
            rows = prod(dim.fixed_value for dim in value_type.shape[:-1])
            mapping = {"task_mapping": TaskLaunchRecipe(rows, 2, "ordinary").to_data()}
        corex_mapping = {}
        if (
            not dynamic
            and corex_g32_diagnostic(context)
            and node.op == "nn.staged_routing"
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and mesh in (None, ExecutionMesh.fixed((1,)))
        ):
            bias_type = context.module.node_map[node.inputs[1]].type
            recipe = corex_staged_routing_recipe(source.type, bias_type, node.type, node.attrs)
            if recipe is not None:
                corex_mapping = {
                    "corex_staged_routing_tiles": True,
                    "task_mapping": recipe.to_data(),
                }
        implementations = context.implementations("staged_routing", indexing="local")
        softmax = single_row and node.attrs["scoring"] == "softmax" and node.attrs["k"] <= 8 and (
            context.module.node_map[node.inputs[1]].op == "builtin.none"
        )
        candidates = []
        for implementation in implementations:
            if implementation.contract.get("fused_projection"):
                continue
            tile = int(implementation.parameters["elements_per_program"])
            if implementation.contract.get("single_row_softmax") and not (softmax and tile == extent):
                continue
            if tile >= extent and (implementation.variant != "warp" or warp):
                semantic_parameters = (
                    corex_mapping if corex_mapping and implementation.variant == "local" else mapping
                )
                candidates.append(
                    context.configure_implementation(implementation, semantic_parameters=semantic_parameters)
                )
        if not candidates:
            available = tuple(int(implementation.parameters["elements_per_program"])
                             for implementation in implementations)
            raise CodegenError(
                "StagedRouting has no complete local tile for router extent "
                f"{extent}; available single-tile extents are {available}."
            )
        candidates.sort(key=lambda candidate: int(candidate.parameters["elements_per_program"]))
        return TritonCandidateProposal(
            candidates, context.choose_default("staged_routing", candidates, node=node,
                                               portable_fallback=candidates[0].id))


class GroupRoutesCandidateProvider:
    op_names = frozenset({"nn.group_routes"})

    def propose(self, node, context):
        from flagmega.codegen.triton.candidates.core import _default_proposal

        return _default_proposal(context, node, "staged_routing", tuple(
            context.configure_implementation(impl, semantic_parameters={
                "task_mapping": TaskLaunchRecipe(1, 1, "ordinary").to_data()})
            for impl in context.implementations("staged_routing") if impl.variant == "group_routes"))


def routing_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _parameter, _pointer
    from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active

    fused = raw["variant"] == "router_topk"
    values = _buffer(raw, "outputs", "result_0")
    indices = _buffer(raw, "outputs", "result_1")
    result_type = TupleType((_tensor_type(values["abi"]), _tensor_type(indices["abi"])))
    router = {}
    if fused:
        value = _buffer(raw, "inputs", "value")
        weight = _buffer(raw, "inputs", "weight")
        source = _buffer(raw, "workspaces", "router_logits")
        flags = _buffer(raw, "workspaces", "router_flags")
        args = tuple(Node(name, "builtin.var", (), _tensor_type(binding["abi"]))
                     for name, binding in (("value", value), ("weight", weight)))
        fused_attrs = RouterStagedTopK.normalize_attrs(raw["semantic_attrs"])
        attrs = StagedRouting.normalize_attrs(fused_attrs["routing"])
        inferred = RouterStagedTopK.infer_type(args, fused_attrs)
        bias = None
        width, hidden = weight["abi"]["local_capacity_shape"]
        tile_n = int(raw["parameters"]["router_tile_n"])
        block_k = int(raw["parameters"]["router_block_k"])
        stream_ordered = raw["parameters"].get("router_stream_ordered", False)
        if (width != raw["parameters"]["elements_per_program"]
                or hidden != raw["parameters"].get("router_k", hidden)
                or min(tile_n, block_k) < 1 or tile_n & (tile_n - 1) or block_k & (block_k - 1)
                or width % (tile_n * (2 if stream_ordered else 1)) or hidden % block_k
                or tuple(source["abi"]["local_capacity_shape"]) != (1, width)
                or tuple(flags["abi"]["local_capacity_shape"]) != (width,)):
            raise CodegenError("Fused router workspaces or projection tile differ from the validated schedule.")
        if stream_ordered:
            # Widen the output tile without changing the FP32 reduction tree.
            tile_n *= 2
        router = {
            "activation": _pointer(value), "weight": _pointer(weight), "flags": _pointer(flags),
            "activation_offset": emit_local_scalar_offset(value["abi"], ("0", "_fm_router_cols")),
            "activation_row_offset": emit_local_scalar_offset(value["abi"], ("0", "_fm_router_lanes")),
            "weight_offset": emit_local_scalar_offset(
                weight["abi"], ("_fm_router_rows[:, None]", "_fm_router_cols[None, :]")
            ),
            "flags_offset": emit_local_scalar_offset(flags["abi"], ("_fm_offsets",)),
            "epoch_offset": emit_local_scalar_offset(flags["abi"], (f"_fm_router_pid * {tile_n}",)),
            "block_flags_offset": emit_local_scalar_offset(flags["abi"], ("_fm_router_rows",)),
            "logits_tile_offset": emit_local_scalar_offset(source["abi"], ("0", "_fm_router_rows")),
            "router_tile_n": tile_n, "router_block_k": block_k, "router_k": hidden,
            **({
                "phased_whole_head": True,
                "phase_launches": (("project", width // tile_n, 4), ("core", 1, 4)),
            } if stream_ordered else {}),
        }
    else:
        source = _buffer(raw, "inputs", "value")
        bias = _buffer(raw, "inputs", "bias") if _parameter(raw, "inputs", "bias").get("buffers") else None
        attrs = StagedRouting.normalize_attrs(raw["semantic_attrs"])
        source_type = _tensor_type(source["abi"])
        bias_node = (Node("bias", "builtin.none", (), NoneType()) if bias is None
                     else Node("bias", "builtin.var", (), _tensor_type(bias["abi"])))
        inferred = StagedRouting.infer_type((Node("source", "builtin.var", (), source_type), bias_node), attrs)
    if inferred != result_type:
        raise CodegenError("Routing tuple buffers disagree with the inferred materialized-axis contract.")
    axis = len(source["abi"]["local_capacity_shape"]) - 1
    domain = local_reduction_domain(source["abi"], (axis, ), int(raw["parameters"]["elements_per_program"]),
                                    dynamic_rows=raw.get("corex_dynamic", False))
    if not 0 < domain["capacity"] <= domain["tile"]:
        raise CodegenError("Staged routing implementation requires one complete local reduction tile.")
    if raw["variant"] == "warp" and (domain["rows"] != 1 or attrs["arithmetic"] != "standard"):
        raise CodegenError("Warp routing requires one local row and standard routing arithmetic.")
    if raw["variant"] in ("vector_topk", "router_topk") and (
            domain["rows"] != 1 or domain["capacity"] != domain["tile"] or bias is not None
            or attrs["scoring"] != "softmax" or attrs["arithmetic"] != "standard" or attrs["k"] > 8):
        raise CodegenError("Ascend vector TopK requires one complete, unbiased softmax row and k <= 8.")
    corex_fields = (
        _validate_corex_staged_routing_tiles(raw, source, bias, values, indices, result_type, attrs)
        if "corex_staged_routing_tiles" in raw["parameters"]
        else {}
    )
    coordinates = list(domain["coordinates"])
    coordinates[axis] = "_fm_selected_offsets"
    return {
        **domain, **router,
        "reuse_unbiased_score": raw["parameters"].get("reuse_unbiased_score", False),
        **({"row_task": True} if "task_mapping" in raw["parameters"]
           and raw["variant"] == "local" and (
               source["abi"].get("active_shape_data") or raw["parameters"].get("verify_row_task")
           ) else {}),
        **corex_fields,
        "k": attrs["k"], "scoring": attrs["scoring"], "normalize": attrs["normalize"],
        "scaling": repr(float(attrs["scaling"])),
        "arithmetic": attrs["arithmetic"],
        "score_groups": domain["tile"] // 8,
        "score_group_steps": (domain["tile"] // 8).bit_length() - 1,
        "has_bias": bias is not None,
        "selected_tile": 1 << (attrs["k"] - 1).bit_length(),
        "source": _pointer(source), "source_offset": emit_local_scalar_offset(source["abi"], domain["coordinates"]),
        "bias": _pointer(bias) if bias is not None else None,
        # The bias is one entry per expert: address it by the reduction-axis
        # coordinate alone, independent of the row loop.
        "bias_offset": None if bias is None else emit_local_scalar_offset(
            bias["abi"], (domain["coordinates"][axis], )),
        "values_pointer": _pointer(values), "indices_pointer": _pointer(indices),
        "values_offset": emit_local_scalar_offset(values["abi"], coordinates),
        "indices_offset": emit_local_scalar_offset(indices["abi"], coordinates),
        "values_active": _canonical_writer_active(values["abi"]),
        "indices_active": _canonical_writer_active(indices["abi"]),
    }


def _validate_corex_staged_routing_tiles(raw, source, bias, values, indices, result_type, attrs):
    task_mapping = raw["parameters"].get("task_mapping")
    source_abi = source["abi"]
    values_abi = values["abi"]
    indices_abi = indices["abi"]
    abis = [source_abi, values_abi, indices_abi]
    if bias is not None:
        abis.append(bias["abi"])
    source_physical = source_abi.get("physical_buffer")
    values_physical = values_abi.get("physical_buffer")
    indices_physical = indices_abi.get("physical_buffer")
    bias_physical = None if bias is None else bias["abi"].get("physical_buffer")
    if (
        raw.get("platform") != "iluvatar"
        or raw.get("variant") != "local"
        or raw["parameters"].get("corex_staged_routing_tiles") is not True
        or not source_abi.get("active_shape_data")
        or not values_abi.get("active_shape_data")
        or not indices_abi.get("active_shape_data")
        or any(
            abi.get("owner_count") != 1
            or int(abi.get("pool_scope_stride_bytes", 0)) != 0
            or not isinstance(abi.get("physical_buffer"), str)
            or not abi.get("physical_buffer")
            for abi in abis
        )
        or values_physical == indices_physical
        or values_physical in (source_physical, bias_physical)
        or indices_physical in (source_physical, bias_physical)
        or not isinstance(task_mapping, Mapping)
        or "work_size" not in task_mapping
    ):
        raise CodegenError("CoreX staged_routing tiles require a complete ordinary task mapping.")
    try:
        recipe = TaskLaunchRecipe.from_data(task_mapping)
    except IRSchemaError as error:
        raise CodegenError("CoreX staged_routing tiles require a complete ordinary task mapping.") from error
    source_type = _tensor_type(source_abi)
    bias_type = NoneType() if bias is None else _tensor_type(bias["abi"])
    expected = corex_staged_routing_recipe(source_type, bias_type, result_type, attrs)
    if (
        recipe.program_kind.value != "ordinary"
        or recipe.tile_size != 1
        or expected is None
        or expected != recipe
    ):
        raise CodegenError("CoreX staged_routing tiles require a complete ordinary task mapping.")
    return {
        "row_task": True,
        "requires_task_launch": True,
        "task_launch_recipe": recipe.to_data(),
    }


def group_routes_call(raw):
    ids, result = _buffer(raw, "inputs", "router_expert_ids"), _buffer(raw, "outputs", "result")
    experts, rows = (int(raw["semantic_attrs"][name]) for name in ("experts", "rows"))
    (_, routes), shape = (_static_shape(item["abi"], "logical_shape") for item in (ids, result))
    table, order, length, _ = group_layout(routes, experts, rows)
    for item in (ids, result):
        abi = item["abi"]
        if (_static_shape(abi, "local_capacity_shape") != _static_shape(abi, "logical_shape")
                or abi["scalar_storage_strides"][-1] != 1 or abi["owner_count"] != 1):
            raise CodegenError("Route grouping needs dense storage with one owner.")
    if shape != (1, length) or result["abi"]["scalar_dtype"] != "int32":
        raise CodegenError("Route grouping result has the wrong layout.")
    return {
        "ids": _pointer(ids), "result": _pointer(result), "routes": routes, "experts": experts,
        "group_rows": rows, "tile_table": table, "route_order": order, "cpp_task_mapping": "independent-cta",
    }
