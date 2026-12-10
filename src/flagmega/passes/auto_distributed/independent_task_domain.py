# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Choose one buffer owner for kernels that launch independent CTA tasks."""

from collections import defaultdict
from dataclasses import replace
from math import prod

from flagmega.ir import DType, IRModule, TensorType, TupleType, VectorType, logical_type
from flagmega.ir.execution_mesh import ExecutionMesh, node_execution_mesh, with_execution_mesh
from flagmega.codegen.triton.formats import get_block_format_trait
from flagmega.codegen.triton.vectorization import ELEMENTWISE_OP_NAMES
from flagmega.codegen.triton.kernel_programs import iq4_schedule_supports_k, q5_v4_geometry_supports_k


_STANDALONE_MESHES = {
    "nn.swiglu_block_scaled_matmul": ExecutionMesh.dynamic(),
    "nn.gated_residual_inject": ExecutionMesh.fixed((1,)),
}

_ATTENTION_FAMILIES = {
    "nn.dsa_paged_attention": "dsa_paged_attention",
    "nn.dsa_paged_attention_gated": "dsa_paged_attention",
    "nn.rms_norm_rope": "rms_norm_rope",
}

_ROW_TASK_FAMILIES = {
    "math.block_scaled_matmul": "block_fp8",
    "nn.gated_block_scaled_matmul": "gated_block_fp8",
    "nn.interleaved_projection": "interleaved_projection",
}
_ROW_TASK_MODES = {
    "IQ4_XS": "ggml_q8_1_fp32",
    "Q5_K": "ggml_q8_1_ds4",
    "Q6_K": "ggml_q8_1",
}


_HC_PRE_FAMILIES = {
    "nn.hc_pre_norm": "hc_pre_norm",
    "nn.hc_pre_down_gate": "hc_pre_down_gate",
    "nn.hc_pre_collapse": "hc_pre_collapse",
}
_ONE_OWNER = ExecutionMesh.fixed((1,))
_DYNAMIC = ExecutionMesh.dynamic()
_HC_DYNAMIC_OPS = frozenset({"nn.hc_pre_norm", "nn.hc_pre_collapse"})


def _ordinary(node, *, dynamic: bool = False):
    node = with_execution_mesh(node, _DYNAMIC if dynamic else _ONE_OWNER)
    return replace(node, metadata={**node.metadata, "kernel_program_kind": "ordinary"})


def _task_domain_beats_cooperative(weight_bytes, rows, tile_n, sm_waves, topology, cost_model,
                                  *, connected=False, isolated=False):
    waves = max(1, sm_waves // 2) if connected else sm_waves
    if rows < tile_n * waves and not (connected and tile_n == 2):
        return False
    bandwidth = cost_model.chip_global_read_bytes_per_cycle
    grid_sync = cost_model.grid_synchronization_cycles
    # The existing persistent region still pays its barrier after the cut.
    # Charge one additional ordinary launch and compare the two DRAM paths.
    coop_cycles = weight_bytes * 3.5 / bandwidth + grid_sync
    if connected:
        coop_cycles += grid_sync
    launch = 0 if isolated else topology.ordinary_launch_cycles
    task_cycles = weight_bytes * 1.15 / bandwidth + grid_sync + launch
    return coop_cycles > task_cycles


def _matrix_extents(value_type, *, known_rows=None):
    tensor = logical_type(value_type)
    if not isinstance(tensor, TensorType) or tensor.rank != 2 or not tensor.shape[1].is_fixed:
        return None
    rows, width = tensor.shape
    count = rows.fixed_value if rows.is_fixed else known_rows
    return (count, width.fixed_value) if type(count) is int else None


def _row_task_tile(implementation, node, rows, k):
    attrs = node.attrs
    encoding = attrs["weight_encoding"]
    if implementation.contract.get("weight_encoding") != encoding:
        return None
    params = implementation.parameters
    if encoding == "IQ4_XS":
        if not params.get("iq4_xs_dp4a") or not iq4_schedule_supports_k(params, k):
            return None
    elif encoding == "Q5_K":
        if not any(params.get(key) for key in ("q5_k_dp4a", "q5_k_dp4a_v2", "q5_k_dp4a_v3", "q5_k_dp4a_v4")):
            return None
        if params.get("q5_k_dp4a_v2") and k % 512:
            return None
        if params.get("q5_k_dp4a_v3") and k not in (512, 2048):
            return None
        if params.get("q5_k_dp4a_v4") and not q5_v4_geometry_supports_k(params, k):
            return None
    elif not params.get("q6_k_dp4a") or k % 512:
        return None

    tile = params.get("dp4a_tile_n", 8)
    if rows <= tile or rows % tile:
        return None
    if node.op == "nn.interleaved_projection" and (k != 2048 or attrs["feature_shape"][-1] % tile):
        return None
    return tile


def _is_isolated_between_non_persistent(node, fixed_non_persistent_ids, consumers, exposed):
    activation = node.inputs[0]
    users = consumers[node.id]
    return (node.id not in exposed and activation in fixed_non_persistent_ids and bool(users)
            and all(user.id in fixed_non_persistent_ids for user in users))


def _select_row_tasks(node, module, implementations, topology, cost_model, sm_waves, *, connected=False, isolated=False):
    if node.metadata.get("kernel_program_kind") not in (None, "ordinary"):
        return False
    attrs = node.attrs
    encoding = attrs.get("weight_encoding")
    trait = get_block_format_trait(encoding)
    mode = _ROW_TASK_MODES.get(encoding)
    if (trait is None or mode is None or mode != attrs.get("activation_quantization")
            or (attrs.get("weight_block_n"), attrs.get("weight_block_k")) != (1, trait.superblock_k)):
        return False
    activation, weight = (module.node_map[value].type for value in node.inputs[:2])
    activation_shape = _matrix_extents(activation, known_rows=module.metadata.get("tokens_per_call"))
    weight_shape = _matrix_extents(weight)
    if activation_shape is None or weight_shape is None or logical_type(weight).dtype != DType.UINT8:
        return False
    tokens, k = activation_shape
    rows, row_bytes = weight_shape
    if node.op == "math.block_scaled_matmul" and k < 2048 and not connected and not (isolated and k >= 512):
        return False
    if tokens != 1 or k < 256 or k % 256 or not trait.supports_shape(rows, k) or row_bytes != trait.row_bytes(k):
        return False
    tiles = (tile for impl in implementations if (tile := _row_task_tile(impl, node, rows, k)) is not None)
    if not connected:
        tiles = (tile for tile in tiles if tile >= 4)
    return any(_task_domain_beats_cooperative(rows * row_bytes, rows, tile, sm_waves, topology, cost_model,
                                              connected=connected, isolated=isolated) for tile in tiles)


_QSA_EPILOGUES = ELEMENTWISE_OP_NAMES | {
    "nn.norm_stats", "nn.norm_apply", "nn.rope", "ftt.vectorized_rope", "ntt.vectorized_rope",
    "tensors.reshape", "tensors.cast", "tensors.pack", "tensors.unpack", "tensors.bitcast",
    "builtin.get_item", "builtin.tuple",
}


def _scalar_elements(value):
    value = logical_type(value)
    if isinstance(value, TupleType):
        return sum(_scalar_elements(field) for field in value.fields)
    if not isinstance(value, TensorType) or any(not dim.is_fixed for dim in value.shape):
        return float("inf")
    lanes = value.dtype.lane_count if isinstance(value.dtype, VectorType) else 1
    return lanes * prod(dim.fixed_value for dim in value.shape)


def _qsa_domains(module, row_impls, catalog):
    """Find short projection tails ending at the indexer or its attention cache."""
    if not any(impl.facts.get("phased_qsa") for impl in catalog.find("qsa_indexer")):
        return set()
    by_id = module.node_map
    supported_updates = any(impl.variant == "decode_local" for impl in catalog.find("update_paged_attention_kv_cache"))
    ordinary = set()
    row_tiles = tuple(impl for impl in row_impls["math.block_scaled_matmul"]
                      if (impl.parameters.get("dp4a_tile_n"), impl.parameters.get("dp4a_warps")) == (4, 4)
                      and (impl.parameters.get("iq4_schedule") or impl.parameters.get("q5_k_dp4a_v4")))

    def open_domain(node):
        return (node.metadata.get("execution_mesh") is None
                and node.metadata.get("kernel_program_kind") in (None, "ordinary"))

    def projection_tail(node_id):
        node = by_id[node_id]
        if not open_domain(node):
            return set()
        if node.op == "math.matmul" and node.attrs.get("round_product"):
            return {node_id}
        if node.op == "math.block_scaled_matmul":
            x, w = (module.node_map[value].type for value in node.inputs[:2])
            x_shape, w_shape = _matrix_extents(x), _matrix_extents(w)
            if (x_shape is not None and w_shape is not None and x_shape[0] == 1
                    and logical_type(x).dtype == DType.FLOAT32 and logical_type(w).dtype == DType.UINT8
                    and node.attrs.get("activation_quantization") == _ROW_TASK_MODES.get(node.attrs.get("weight_encoding"))
                    and any(_row_task_tile(impl, node, w_shape[0], x_shape[1]) for impl in row_tiles)):
                return {node_id}
        if node.op in _QSA_EPILOGUES and _scalar_elements(node.type) <= 1024:
            sources = set().union(*(projection_tail(value) for value in node.inputs))
            if sources:
                return sources | {node_id}
        return set()

    def add_cache_updates(value):
        node = by_id[value]
        while (supported_updates and node.op == "nn.update_paged_attention_kv_cache"
               and open_domain(node) and _scalar_elements(by_id[node.inputs[0]].type) <= 1024):
            slots = logical_type(by_id[node.inputs[0]].type)
            token_extent = slots.shape[node.attrs["layout"].index("seq")]
            if not token_extent.is_fixed or token_extent.fixed_value != 1:
                break
            ordinary.add(node.id)
            ordinary.update(projection_tail(node.inputs[0]))
            node = by_id[node.inputs[1]]

    for node in module.nodes:
        if node.op == "nn.qsa_indexer" and open_domain(node):
            ordinary.add(node.id)
            ordinary.update(projection_tail(node.inputs[0]))
            add_cache_updates(node.inputs[1])
    for node in module.nodes:
        if node.op in {"nn.dsa_paged_attention", "nn.dsa_paged_attention_gated"} and node.inputs[1] in ordinary:
            add_cache_updates(node.inputs[2])
    return ordinary


def apply_independent_task_domains(module: IRModule, target) -> IRModule:
    topology = getattr(getattr(target, "machine", None), "topology", None)
    cost = getattr(target, "distributed_operation_cost_model", None)
    catalog = getattr(target, "triton_implementation_model", None)
    if topology is None or cost is None or catalog is None or getattr(target, "codegen_backend", None) not in (None, "triton"):
        return module
    cost_model = cost()
    if cost_model is None:
        return module
    catalog = catalog() if callable(catalog) else catalog
    row_impls = {op: catalog.find(family) for op, family in _ROW_TASK_FAMILIES.items()}
    fp32_gemv = catalog.find("dense_matmul", input_kind="logical", required_input_dtype="float32",
                             supports_task_launch_recipe=True)
    routing_tiles = tuple(impl.parameters["elements_per_program"]
                          for impl in catalog.find("staged_routing", indexing="local"))
    qsa_ordinary = _qsa_domains(module, row_impls, catalog)
    warp_gemv = any(impl.variant == "warp_gemv" for impl in catalog.find("dense_matmul"))
    whole_heads = tuple(impl for impl in catalog.find("gdn_recurrent") if impl.facts.get("whole_head_cta") is True)
    attention_impls = {op: catalog.find(family, mode="decode") for op, family in _ATTENTION_FAMILIES.items()}
    placements = getattr(getattr(target, "options", None), "placements", ())
    owners = max((prod(placement.hierarchy) for placement in placements), default=topology.sm_count)
    sm_waves = min(topology.sm_count, owners)

    hc_ops = {op for op, family in _HC_PRE_FAMILIES.items()
              if any(not impl.facts.get("internal_grid_barriers") and "grid_sync" not in impl.requires
                     for impl in catalog.find(family))}
    ordinary = {
        node.id: _ordinary(node, dynamic=node.op in _HC_DYNAMIC_OPS) for node in module.nodes
        if node.op in hc_ops and cost_model.grid_synchronization_cycles > 0
        and node.metadata.get("execution_mesh") is None
        and node.metadata.get("kernel_program_kind") in (None, "ordinary")
        and (_matrix_extents(module.node_map[node.inputs[0]].type,
                             known_rows=module.metadata.get("tokens_per_call")) or (None,))[0] == 1
    }
    def standalone(node):
        mesh = _STANDALONE_MESHES.get(node.op)
        if mesh is None or node_execution_mesh(node) is not None or node.metadata.get("kernel_program_kind") is not None:
            return node
        return with_execution_mesh(replace(node, metadata={**node.metadata, "kernel_program_kind": "ordinary"}), mesh)

    annotated = tuple(map(standalone, module.nodes))
    if annotated != module.nodes:
        module = replace(module, nodes=annotated)
    fixed_non_persistent_ids = {
        node.id for node in module.nodes
        if (mesh := node_execution_mesh(node)) is not None
        and node.metadata.get("kernel_program_kind") in (None, "ordinary")
        and mesh.fixed_size in (None, 1)
        and not node.op.startswith("builtin.")
    }
    exposed = {value for function in module.functions for value in (*function.parameters, *function.outputs)}
    consumers = defaultdict(list)
    for node in module.nodes:
        for operand in node.inputs:
            consumers[operand].append(node)

    def is_ordinary_hc(node):
        node = ordinary.get(node.id, node)
        return (node.op in _HC_PRE_FAMILIES and node_execution_mesh(node) in (_ONE_OWNER, _DYNAMIC)
                and node.metadata.get("kernel_program_kind") == "ordinary")

    def adjacent_ordinary(node):
        # The Q5 row-task implementations require scalar FP32 destinations.
        # A packed projection still uses the existing cooperative crossover.
        if node.attrs.get("weight_encoding") == "Q5_K" and logical_type(node.type).dtype != DType.FLOAT32:
            return False
        source = module.node_map[node.inputs[0]]
        if source.op == "builtin.get_item":
            source = module.node_map[source.inputs[0]]
        return is_ordinary_hc(source) or any(map(is_ordinary_hc, consumers[node.id]))

    def dense_gemv(node):
        if (node.op != "math.matmul" or not fp32_gemv or bool(node.attrs.get("transpose_a", False))
                or not bool(node.attrs.get("transpose_b", False))):
            return False
        lhs, rhs, result = (logical_type(value) for value in (
            *(module.node_map[operand].type for operand in node.inputs[:2]), node.type))
        if any(not isinstance(value, TensorType) or value.dtype != DType.FLOAT32 for value in (lhs, rhs, result)):
            return False
        source, weight, output = map(_matrix_extents, (lhs, rhs, result))
        if source is None or weight is None or output is None:
            return False
        n, k = weight
        return source == (1, k) and output == (1, n) and n >= 16 and k >= 256

    def single_row_routing(node):
        if node.op != "nn.staged_routing":
            return False
        logits = logical_type(module.node_map[node.inputs[0]].type)
        if (not isinstance(logits, TensorType) or logits.rank < 2
                or any(not dim.is_fixed for dim in logits.shape)):
            return False
        *rows, extent = (dim.fixed_value for dim in logits.shape)
        return prod(rows) == 1 and extent <= 1024 and any(tile >= extent for tile in routing_tiles)

    def assign(node):
        if node.id in ordinary:
            return ordinary[node.id]
        if node.metadata.get("execution_mesh") is not None:
            return node
        if (node.metadata.get("kernel_program_kind") in (None, "ordinary")
                and (node.id in qsa_ordinary
                     or (warp_gemv and node.op == "math.matmul" and node.attrs.get("round_product")))):
            return _ordinary(node)
        if (cost_model.grid_synchronization_cycles > 0
                and node.metadata.get("kernel_program_kind") in (None, "ordinary")
                and (dense_gemv(node) or single_row_routing(node))):
            dynamic = with_execution_mesh(node, ExecutionMesh.dynamic())
            return replace(dynamic, metadata={**dynamic.metadata, "kernel_program_kind": "ordinary"})
        if node.op == "nn.gdn_recurrent_core":
            # The whole-head call already exposes independent work on its
            # state. A one-owner launch keeps the same tensor views and does
            # not need a cooperative grid barrier between heads.
            if cost_model.grid_synchronization_cycles > 0 and any(
                    impl.facts.get("internal_grid_barriers") == 0
                    and impl.facts.get("tasks_per_owner", node.attrs["num_value_heads"]) > 0
                    and impl.matches_whole_head_domain(node, module) for impl in whole_heads):
                return with_execution_mesh(node, ExecutionMesh.fixed((1,), axes=("b",)))
        elif any(impl.matches_whole_head_domain(node, module) for impl in attention_impls.get(node.op, ())):
            return with_execution_mesh(node, ExecutionMesh.fixed((1,), axes=("b",)))
        elif node.op in row_impls:
            connected = node.op == "math.block_scaled_matmul" and adjacent_ordinary(node)
            isolated = _is_isolated_between_non_persistent(node, fixed_non_persistent_ids, consumers, exposed)
            if _select_row_tasks(node, module, row_impls[node.op], topology, cost_model, sm_waves,
                                 connected=connected, isolated=isolated):
                weight = logical_type(module.node_map[node.inputs[1]].type)
                if node.attrs["weight_encoding"] == "Q6_K" or weight.shape[0].fixed_value >= 32768:
                    node = replace(node, metadata={**node.metadata, "record_distribution_selection": True})
                if connected or (isolated and node.op == "math.block_scaled_matmul"):
                    return _ordinary(node)
                return with_execution_mesh(node, _ONE_OWNER)
        return node

    nodes = tuple(map(assign, module.nodes))
    return replace(module, nodes=nodes) if nodes != module.nodes else module
