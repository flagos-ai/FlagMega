# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Choose one buffer owner for kernels that launch independent CTA tasks."""

from collections import defaultdict
from dataclasses import replace
from math import prod

from flagmega.ir import DType, IRModule, TensorType, logical_type
from flagmega.ir.fusion.contracts import ELEMENTWISE_OP_NAMES
from flagmega.ir.schemas.execution_mesh import node_execution_mesh
from flagmega.ir.schemas.paged_attention_layout import (
    ordinary_paged_attention_domain as ordinary_paged_attention_domain,
)
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE
from flagmega.passes.distributed.search.task_domains.dense_decode import _dense_task_legal, _zero_barrier
from flagmega.passes.distributed.search.task_domains.dense_decode import lower_ordinary_decode as lower_ordinary_decode
from flagmega.passes.distributed.search.task_domains.dense_decode import (
    ordinary_decode_is_profitable as ordinary_decode_is_profitable,
)
from flagmega.passes.distributed.search.task_domains.dense_decode import (
    prepare_ordinary_decode as prepare_ordinary_decode,
)
from flagmega.passes.distributed.search.task_domains.dense_decode import (
    supports_ordinary_dense_decode as supports_ordinary_dense_decode,
)
from flagmega.passes.distributed.search.task_domains.prefill import (
    _annotate_standalone_tasks,
    _mark_head_parallel_prefill_tasks,
    _ordinary_hc_nodes,
    _ple_domains,
    _topology_free_prefill,
)
from flagmega.passes.distributed.search.task_domains.row_tasks import (
    _is_isolated_between_non_persistent,
    _matrix_extents,
    _qsa_domains,
    _select_row_tasks,
)
from flagmega.passes.distributed.search.task_domains.types import (
    _ATTENTION_FAMILIES,
    _DYNAMIC,
    _HC_PRE_FAMILIES,
    _ONE_OWNER,
    _ROW_TASK_FAMILIES,
    _ordinary,
)


def apply_independent_task_domains(module: IRModule, target) -> IRModule:
    if module.metadata.get("kernel_program_kind") not in (None, "ordinary"):
        return module
    if getattr(target, "enable_head_parallel_prefill_tasks", False):
        module = _mark_head_parallel_prefill_tasks(module)
    topology = getattr(getattr(target, "machine", None), "topology", None)
    cost = getattr(target, "distributed_operation_cost_model", None)
    lookup = getattr(target, "implementation_catalog", None)
    catalog = None if lookup is None else lookup()
    if topology is None:
        return _topology_free_prefill(module, catalog)
    if cost is None or catalog is None:
        return module
    cost_model = cost()
    if cost_model is None:
        return module
    row_impls = {op: catalog.find(family) for op, family in _ROW_TASK_FAMILIES.items()}
    task_gemv_impls = catalog.find("dense_matmul", input_kind="logical", supports_task_launch_recipe=True)
    single_owner_argmax = any(impl.contract.get("single_owner") is True and _zero_barrier(impl)
                              for impl in catalog.find("greedy_sample", tie_break="lowest_index"))
    dense_decode = module.metadata.get("single_gpu_ordinary_decode") is True
    ple_ordinary = _ple_domains(module)
    routing_tiles = tuple(impl.parameters["elements_per_program"]
                          for impl in catalog.find("staged_routing", indexing="local"))
    prefill = {impl.contract["prefill_op"]: impl for impl in catalog.implementations
               if impl.facts.get("independent_prefill")}
    qsa_ordinary = _qsa_domains(module, row_impls, catalog)
    warp_gemv = any(impl.variant == "warp_gemv" for impl in catalog.find("dense_matmul"))
    whole_heads = tuple(impl for impl in catalog.find("gdn_recurrent") if impl.facts.get("whole_head_cta") is True)
    attention_impls = {op: catalog.find(family, mode="decode") for op, family in _ATTENTION_FAMILIES.items()}
    placements = getattr(getattr(target, "options", None), "placements", ())
    owners = max((prod(placement.hierarchy) for placement in placements), default=topology.sm_count)
    sm_waves = min(topology.sm_count, owners)

    ordinary = _ordinary_hc_nodes(module, catalog, cost_model)
    batched_q6_k = any(impl.variant == "prefill_mma" for impl in row_impls["math.block_scaled_matmul"])
    prefill_tasks = bool(catalog.find("block_fp8", batched_hc8=True))

    verify_tiles = (getattr(target, "enable_verify_row_tasks", False)
                    and module.metadata.get(BINDING_KEY, {}).get("role") == SPECULATIVE_VERIFY_ROLE)
    module = _annotate_standalone_tasks(module, prefill, batched_q6_k, prefill_tasks, verify_tiles)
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

    adjacent_ordinary = _adjacent_hc_domain_predicate(module, is_ordinary_hc, consumers)

    def dense_gemv(node):
        if node.op != "math.matmul" or not _dense_task_legal(node, module, task_gemv_impls):
            return False
        lhs = logical_type(module.node_map[node.inputs[0]].type)
        return (lhs.dtype == DType.FLOAT32 or dense_decode
                or _is_isolated_between_non_persistent(node, fixed_non_persistent_ids, consumers, exposed))

    def single_row_routing(node):
        if node.op != "nn.staged_routing":
            return False
        logits = logical_type(module.node_map[node.inputs[0]].type)
        if (not isinstance(logits, TensorType) or logits.rank < 2
                or any(not dim.is_fixed for dim in logits.shape)):
            return False
        *rows, extent = (dim.fixed_value for dim in logits.shape)
        return prod(rows) == 1 and any(tile >= extent for tile in routing_tiles)

    assign = _independent_task_assignment(
        ordinary,
        dense_decode,
        ple_ordinary,
        qsa_ordinary,
        warp_gemv,
        cost_model,
        dense_gemv,
        single_row_routing,
        module,
        whole_heads,
        attention_impls,
        row_impls,
        adjacent_ordinary,
        fixed_non_persistent_ids,
        consumers,
        exposed,
        topology,
        sm_waves,
        getattr(target, "quantized_row_task_alignment", None),
    )

    nodes = tuple(map(assign, module.nodes))
    if (single_owner_argmax and cost_model.grid_synchronization_cycles > 0
            and (ordinary or fixed_non_persistent_ids or qsa_ordinary
                 or any(node.metadata.get("kernel_program_kind") == "ordinary" for node in nodes))):
        nodes = tuple(
            _ordinary(node) if node.op == "nn.greedy_sample" and node_execution_mesh(node) is None
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and (_matrix_extents(module.node_map[node.inputs[0]].type) or (None,))[0] == 1
            else node for node in nodes
        )
    return replace(module, nodes=nodes) if nodes != module.nodes else module


def _adjacent_hc_domain_predicate(module, is_ordinary_hc, consumers):
    def adjacent_ordinary(node):
        # The Q5 row-task implementations require scalar FP32 destinations.
        # A packed projection still uses the existing cooperative crossover.
        if node.attrs.get("weight_encoding") == "Q5_K" and logical_type(node.type).dtype != DType.FLOAT32:
            return False
        source = module.node_map[node.inputs[0]]
        if source.op == "builtin.get_item":
            source = module.node_map[source.inputs[0]]
        return is_ordinary_hc(source) or any(map(is_ordinary_hc, consumers[node.id]))
    return adjacent_ordinary


def _independent_task_assignment(
    ordinary,
    dense_decode,
    ple_ordinary,
    qsa_ordinary,
    warp_gemv,
    cost_model,
    dense_gemv,
    single_row_routing,
    module,
    whole_heads,
    attention_impls,
    row_impls,
    adjacent_ordinary,
    fixed_non_persistent_ids,
    consumers,
    exposed,
    topology,
    sm_waves,
    quantized_row_task_alignment,
):
    int8_projection = any(impl.parameters.get("int8_chunk_k") for impl in row_impls["math.block_scaled_matmul"])

    def assign(node):
        if node.id in ordinary:
            return ordinary[node.id]
        if node.metadata.get("execution_mesh") is not None or node.metadata.get("kernel_program_kind") not in (
            None,
            "ordinary",
        ):
            return node
        if dense_decode and node.op.startswith(("math.", "nn.", "ftt.", "tensors.")):
            return _ordinary(node)
        if node.id in ple_ordinary:
            return _ordinary(node)
        if (node.metadata.get("kernel_program_kind") in (None, "ordinary")
                and (node.id in qsa_ordinary
                     or (warp_gemv and node.op == "math.matmul" and node.attrs.get("round_product")))):
            return _ordinary(node)
        if (cost_model.grid_synchronization_cycles > 0
                and node.metadata.get("kernel_program_kind") in (None, "ordinary")
                and (dense_gemv(node) or single_row_routing(node))):
            return _ordinary(node, dynamic=True)
        if node.op in ELEMENTWISE_OP_NAMES and isinstance(node.type, TensorType):
            shape = node.type.shape
            if (any(not axis.is_fixed for axis in shape)
                    and all(axis.minimum is not None and axis.minimum > 0 and axis.maximum is not None
                            for axis in shape)):
                return _ordinary(node, dynamic=True)
        if node.op == "nn.gdn_recurrent_core":
            # The whole-head call already exposes independent work on its
            # state. A one-owner launch keeps the same tensor views and does
            # not need a cooperative grid barrier between heads.
            if cost_model.grid_synchronization_cycles > 0 and any(
                    impl.facts.get("internal_grid_barriers") == 0
                    and impl.facts.get("tasks_per_owner", node.attrs["num_value_heads"]) > 0
                    and impl.matches_whole_head_domain(node, module) for impl in whole_heads):
                return _ordinary(node, axes=("b",))
        elif any(impl.matches_whole_head_domain(node, module) for impl in attention_impls.get(node.op, ())):
            return _ordinary(node, axes=("b",))
        elif node.op in row_impls:
            if (int8_projection and node.op == "math.block_scaled_matmul"
                    and node.attrs.get("activation_quantization") == "none"
                    and node.attrs["weight_block_k"] == 128 and node.id in exposed):
                weight = logical_type(module.node_map[node.inputs[1]].type)
                extent = _matrix_extents(weight)
                if (weight.dtype == DType.UINT8 and extent is not None and extent[0] >= 32768
                        and extent[0] % 8 == 0 and extent[1] % 512 == 0
                        and (_matrix_extents(node.type) or (None,))[0] == 1):
                    return _ordinary(node)
            connected = node.op == "math.block_scaled_matmul" and adjacent_ordinary(node)
            isolated = _is_isolated_between_non_persistent(node, fixed_non_persistent_ids, consumers, exposed)
            if _select_row_tasks(node, module, row_impls[node.op], topology, cost_model, sm_waves,
                                 connected=connected, isolated=isolated, alignment=quantized_row_task_alignment):
                weight = logical_type(module.node_map[node.inputs[1]].type)
                if node.attrs["weight_encoding"] == "Q6_K" or weight.shape[0].fixed_value >= 32768:
                    node = replace(node, metadata={**node.metadata, "record_distribution_selection": True})
                return _ordinary(node)
        return node
    return assign
