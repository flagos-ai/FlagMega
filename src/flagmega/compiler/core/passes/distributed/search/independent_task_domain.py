# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Choose one buffer owner for kernels that launch independent dynamic CTA tasks."""

from collections import defaultdict
from dataclasses import replace

from flagmega.compiler.core.passes.distributed.search.task_domains.dense_decode import _dense_task_legal, _zero_barrier
from flagmega.compiler.core.passes.distributed.search.task_domains.dense_decode import (
    lower_ordinary_decode as lower_ordinary_decode,
)
from flagmega.compiler.core.passes.distributed.search.task_domains.dense_decode import (
    ordinary_decode_is_profitable as ordinary_decode_is_profitable,
)
from flagmega.compiler.core.passes.distributed.search.task_domains.dense_decode import (
    prepare_ordinary_decode as prepare_ordinary_decode,
)
from flagmega.compiler.core.passes.distributed.search.task_domains.dense_decode import (
    supports_ordinary_dense_decode as supports_ordinary_dense_decode,
)
from flagmega.compiler.core.passes.distributed.search.task_domains.standalone import (
    annotate_standalone_tasks,
    annotate_topology_free_tasks,
    catalog_independent_task_ops,
    mark_multi_token_head_tasks,
)
from flagmega.compiler.core.passes.distributed.search.task_domains.types import (
    _is_isolated_between_non_persistent,
    _matrix_extents,
    _ordinary,
)
from flagmega.ir import DistributedType, DType, IRModule, QuantizedTensorType, TensorType, logical_type
from flagmega.ir.fusion.contracts import ELEMENTWISE_OP_NAMES
from flagmega.ir.schemas.execution_mesh import node_execution_mesh
from flagmega.ir.schemas.paged_attention_layout import (
    ordinary_paged_attention_domain as ordinary_paged_attention_domain,
)
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE


def _annotate_quantized_standalone_tasks(module: IRModule, catalog) -> IRModule:
    if catalog is None or not catalog.find("quantized_matmul", standalone_tasks=True):
        return module
    nodes = tuple(
        _ordinary(node, dynamic=True)
        if (node.op == "math.matmul" and node_execution_mesh(node) is None
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and isinstance(module.node_map[node.inputs[1]].type, QuantizedTensorType))
        else node
        for node in module.nodes
    )
    return replace(module, nodes=nodes) if nodes != module.nodes else module


def _annotate_single_owner_argmax(module: IRModule, nodes, *, enabled: bool):
    if not enabled:
        return nodes
    return tuple(
        _ordinary(node) if (
            node.op == "nn.greedy_sample"
            and node_execution_mesh(node) is None
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and (_matrix_extents(module.node_map[node.inputs[0]].type) or (None,))[0] == 1
        ) else node
        for node in nodes
    )


def apply_independent_task_domains(module: IRModule, target) -> IRModule:
    if module.metadata.get("kernel_program_kind") not in (None, "ordinary"):
        return module
    if getattr(target, "enable_multi_token_head_tasks", False):
        module = mark_multi_token_head_tasks(module)
    topology = getattr(getattr(target, "machine", None), "topology", None)
    cost = getattr(target, "distributed_operation_cost_model", None)
    lookup = getattr(target, "implementation_catalog", None)
    catalog = None if lookup is None else lookup()
    hardware = getattr(target, "hardware", None)
    thresholds = hardware.policy_thresholds if hardware is not None else None
    verify_min_elements = int(getattr(thresholds, "verify_row_task_min_elements", 2048))

    module = _annotate_quantized_standalone_tasks(module, catalog)
    if topology is None:
        module = annotate_topology_free_tasks(module, catalog)
        return annotate_standalone_tasks(module, {}, False, verify_min_elements=verify_min_elements)
    if cost is None or catalog is None:
        return module
    cost_model = cost()
    if cost_model is None:
        return module

    task_gemv_impls = catalog.find("dense_matmul", input_kind="logical", supports_task_launch_recipe=True)
    single_owner_argmax = any(
        impl.contract.get("single_owner") is True and _zero_barrier(impl)
        for impl in catalog.find("greedy_sample", tie_break="lowest_index")
    )
    dense_decode = module.metadata.get("single_gpu_ordinary_decode") is True
    independent = catalog_independent_task_ops(catalog)
    warp_gemv = any(impl.variant == "warp_gemv" for impl in catalog.find("dense_matmul"))
    verify_tiles = (
        getattr(target, "enable_verify_row_tasks", False)
        and module.metadata.get(BINDING_KEY, {}).get("role") == SPECULATIVE_VERIFY_ROLE
    )
    module = annotate_standalone_tasks(module, independent, verify_tiles, verify_min_elements=verify_min_elements)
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

    capability = getattr(target, "capability", None)
    placements = getattr(getattr(target, "options", None), "placements", ())
    single_owner_no_coop = (
        bool(getattr(target, "ordinary_decode", False))
        and capability is not None
        and not getattr(capability, "supports_cooperative_grid", True)
        and bool(placements)
        and all(placement.size == 1 for placement in placements)
    )

    def dense_gemv(node):
        if node.op != "math.matmul" or not _dense_task_legal(node, module, task_gemv_impls):
            return False
        lhs = logical_type(module.node_map[node.inputs[0]].type)
        unsharded_result = not isinstance(node.type, DistributedType) or node.type.placement.size == 1
        return (
            lhs.dtype == DType.FLOAT32
            or dense_decode
            or (single_owner_no_coop and unsharded_result)
            or _is_isolated_between_non_persistent(node, fixed_non_persistent_ids, consumers, exposed)
        )

    def assign(node):
        if node_execution_mesh(node) is not None or node.metadata.get("kernel_program_kind") not in (None, "ordinary"):
            return node
        if dense_decode and node.op.startswith(("math.", "nn.", "ftt.", "tensors.")):
            return _ordinary(node)
        if warp_gemv and node.op == "math.matmul" and node.attrs.get("round_product"):
            return _ordinary(node)
        if cost_model.grid_synchronization_cycles > 0 and dense_gemv(node):
            return _ordinary(node, dynamic=True)
        if node.op in ELEMENTWISE_OP_NAMES and isinstance(node.type, TensorType):
            shape = node.type.shape
            if (any(not axis.is_fixed for axis in shape)
                    and all(axis.minimum is not None and axis.minimum > 0 and axis.maximum is not None
                            for axis in shape)):
                return _ordinary(node, dynamic=True)
        return node

    nodes = tuple(map(assign, module.nodes))
    has_ordinary = bool(fixed_non_persistent_ids) or any(
        node.metadata.get("kernel_program_kind") == "ordinary" for node in nodes
    )
    nodes = _annotate_single_owner_argmax(
        module, nodes, enabled=single_owner_argmax and cost_model.grid_synchronization_cycles > 0 and has_ordinary,
    )
    return replace(module, nodes=nodes) if nodes != module.nodes else module
