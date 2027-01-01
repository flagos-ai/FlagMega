# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative standalone and dynamic-block task-domain admission."""

from dataclasses import replace
from math import prod

from flagmega.compiler.core.passes.distributed.search.task_domains.types import (
    _DYNAMIC,
    _FIXED_ROW_TASK_OPS,
    _ROW_TRANSFORM_OPS,
    _SYMBOLIC_ROW_TASK_OPS,
    _ordinary,
)
from flagmega.ir import IRModule, RefType, TensorType, get_definition, logical_type
from flagmega.ir.fusion.contracts import ELEMENTWISE_OP_NAMES
from flagmega.ir.schemas.execution_mesh import node_execution_mesh, with_execution_mesh
from flagmega.ir.types.dim_expr import is_bounded_rows


def _op_supports_standalone_domain(node, module: IRModule) -> bool:
    definition = get_definition(node.op)
    return definition is not None and definition.supports_standalone_task_domain(node, module)


def _bounded_row_task_domain(node, module: IRModule, *, verify: bool = False, verify_min_elements: int = 2048) -> bool:
    from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T, verify_reduction_rows

    if (node_execution_mesh(node) is not None
            or node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return False
    if verify and node.op == "math.reduce_sum":
        return verify_reduction_rows(node, module.node_map[node.inputs[0]].type) is not None
    if verify and node.op in _FIXED_ROW_TASK_OPS:
        result = logical_type(node.type)
        if (isinstance(result, TensorType) and result.shape
                and is_bounded_rows(result.shape[0], max_rows=MAX_SMALL_T)
                and all(dim.is_fixed for dim in result.shape[1:])):
            elements = prod(dim.maximum for dim in result.shape) * getattr(result.dtype, "lane_count", 1)
            return elements >= verify_min_elements
    if node.op in _SYMBOLIC_ROW_TASK_OPS:
        shape = logical_type(node.type).shape
        if not shape or shape[0].is_fixed or not is_bounded_rows(shape[0], min_rows=1 if verify else 2):
            return False
        return shape[0].maximum is not None and all(dim.is_fixed for dim in shape[1:])
    return False


def _is_multi_token_head_task(node, module: IRModule) -> bool:
    if node.metadata.get("kernel_program_kind") not in (None, "ordinary") or node_execution_mesh(node) is not None:
        return False
    tokens_per_call = module.metadata.get("tokens_per_call")
    if tokens_per_call is None or tokens_per_call < 16:
        return False
    if node.op == "math.matmul":
        from flagmega.ir.formats.split_product import split_wmma_shape

        return split_wmma_shape(node, module) is not None
    if node.op in (*ELEMENTWISE_OP_NAMES, *_ROW_TRANSFORM_OPS) and isinstance(node.type, TensorType):
        rows = node.type.shape[0] if node.type.rank >= 2 else None
        return rows is not None and rows.is_fixed and rows.fixed_value == tokens_per_call
    if not node.inputs:
        return False
    first = logical_type(module.node_map[node.inputs[0]].type)
    return (
        isinstance(first, TensorType)
        and first.rank >= 2
        and all(dim.is_fixed for dim in first.shape)
        and first.shape[0].fixed_value == tokens_per_call
        and (_op_supports_standalone_domain(node, module) or node.op.startswith("nn."))
    )


def mark_multi_token_head_tasks(module: IRModule) -> IRModule:
    tiles = tuple(
        _ordinary(node, dynamic=True) if _is_multi_token_head_task(node, module) else node
        for node in module.nodes
    )
    return replace(module, nodes=tiles) if tiles != module.nodes else module


def catalog_independent_task_ops(catalog) -> dict[str, object]:
    if catalog is None:
        return {}
    return {
        op: impl
        for impl in catalog.implementations
        if (op := impl.contract.get("standalone_op") or impl.contract.get("prefill_op")) is not None
        and (impl.facts.get("independent_task_work") or impl.facts.get("independent_prefill"))
    }


def annotate_topology_free_tasks(module: IRModule, catalog) -> IRModule:
    independent = catalog_independent_task_ops(catalog)
    if not independent:
        return module
    return replace(module, nodes=tuple(
        _ordinary(node, dynamic=True)
        if (node.op in independent and node_execution_mesh(node) is None
            and node.metadata.get("kernel_program_kind") is None
            and independent[node.op].prefill_task_work(node, module) is not None) else node
        for node in module.nodes
    ))


def annotate_standalone_tasks(module: IRModule, independent, verify_tiles: bool, *, verify_min_elements: int = 2048):
    def standalone(node):
        if verify_tiles and _bounded_row_task_domain(
            node, module, verify=True, verify_min_elements=verify_min_elements,
        ):
            return _ordinary(node, dynamic=True)
        impl = independent.get(node.op)
        is_dynamic = (
            (impl is not None and impl.prefill_task_work(node, module) is not None)
            or _op_supports_standalone_domain(node, module)
        )
        if (
            node.op == "nn.rotary_embedding"
            and module.metadata.get("single_gpu_ordinary_decode") is True
            and not isinstance(module.node_map[node.inputs[1]].type, RefType)
            and logical_type(module.node_map[node.inputs[1]].type).shape[0].fixed_value == 1
        ):
            is_dynamic = False
        if (
            not is_dynamic
            or node_execution_mesh(node) is not None
            or node.metadata.get("kernel_program_kind") is not None
        ):
            return node
        return with_execution_mesh(
            replace(node, metadata={**node.metadata, "kernel_program_kind": "ordinary"}), _DYNAMIC
        )

    annotated = tuple(map(standalone, module.nodes))
    return replace(module, nodes=annotated) if annotated != module.nodes else module
