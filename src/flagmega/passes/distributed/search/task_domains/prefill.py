# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prefill."""

from dataclasses import replace
from math import prod

from flagmega.ir import DType, IRModule, RefType, TensorType, logical_type
from flagmega.ir.formats.quantized import supports_batched_q6_k
from flagmega.ir.fusion.contracts import ELEMENTWISE_OP_NAMES
from flagmega.ir.schemas.execution_mesh import node_execution_mesh, with_execution_mesh
from flagmega.ir.schemas.paged_attention_layout import direct_paged_attention_supported
from flagmega.ir.schemas.states.gdn import is_ragged_gdn_type, is_singleton_ragged_gdn
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type
from flagmega.ir.types.dim_expr import dim_upper_bound, is_bounded_rows
from flagmega.passes.distributed.search.task_domains.types import (
    _DYNAMIC,
    _FIXED_ROW_TASK_OPS,
    _PREFILL_TRANSFORM_OPS,
    _STANDALONE_MESHES,
    _SYMBOLIC_ROW_TASK_OPS,
    _ordinary,
)


def _ragged_task_domain(node, module):
    if node.op == "nn.sparse_index_select":
        return not isinstance(module.node_map[node.inputs[1]].type, RefType)
    if node.op in {"nn.moe_route", "nn.grouped_matmul", "nn.moe_combine"}:
        return True
    if node.op == "nn.paged_attention":
        return direct_paged_attention_supported(node, module)
    if node.op in {"nn.scaled_dot_product_attention", "nn.rope"}:
        return True
    if node.op in {"nn.update_paged_attention_kv_cache",
                   "nn.update_paged_attention_kv_cache_pair"}:
        return is_ragged_paged_type(module.node_map[node.inputs[1]].type)
    if node.op == "nn.rotary_embedding":
        return not isinstance(module.node_map[node.inputs[1]].type, RefType)
    if node.op == "nn.gated_delta_net":
        return True
    if node.op == "nn.gdn_convolution" and (
        node.attrs.get("dilation", 1) != 1
        or not isinstance(state := module.node_map[node.inputs[1]].type, RefType)
        or "history" in dict(state.fields)
    ):
        return True
    if node.op == "nn.gdn_convolution":
        convolution = node.op == "nn.gdn_convolution"
        state = module.node_map[node.inputs[int(convolution)]].type
        tokens = logical_type(module.node_map[node.inputs[int(not convolution)]].type).shape[0]
        return is_ragged_gdn_type(state) and not (
            len(node.inputs) == (3 if convolution else 9)
            and not module.metadata.get("pinned_readonly") and is_singleton_ragged_gdn(state, tokens)
        )
    if node.op == "tensors.gather":
        value, indices = (logical_type(module.node_map[arg].type) for arg in node.inputs)
        return value.rank > 1 and indices.rank == 1
    return False


def _prefill_task_domain(node, module, *, verify=False):
    from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T, verify_reduction_rows

    if (node_execution_mesh(node) is not None
            or node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return False
    if verify and node.op == "nn.staged_routing":
        shape = logical_type(module.node_map[node.inputs[0]].type).shape
        return len(shape) == 2 and is_bounded_rows(shape[0], max_rows=MAX_SMALL_T) and shape[1].is_fixed
    if verify and node.op in ("math.reduce_sum",  ):
        return verify_reduction_rows(node, module.node_map[node.inputs[0]].type) is not None
    if verify and node.op in _FIXED_ROW_TASK_OPS:
        result = logical_type(node.type)
        if (isinstance(result, TensorType) and result.shape
                and is_bounded_rows(result.shape[0], max_rows=MAX_SMALL_T)
                and all(dim.is_fixed for dim in result.shape[1:])):
            return prod(dim.maximum for dim in result.shape) * getattr(result.dtype, "lane_count", 1) >= 2048
    if node.op in ("nn.rms_norm_rope", "nn.fp32_router_logits"):
        rows = logical_type(module.node_map[node.inputs[0]].type).shape[0]
        upper = dim_upper_bound(rows)
        return upper is not None and rows.value != 1 and is_bounded_rows(rows)
    if node.op in _SYMBOLIC_ROW_TASK_OPS:
        value = module.node_map[node.inputs[0]] if node.op == "nn.staged_routing" else node
        shape = logical_type(value.type).shape
        if not shape or shape[0].is_fixed or not is_bounded_rows(shape[0], min_rows=1 if verify else 2):
            return False
        return shape[0].maximum is not None and all(dim.is_fixed for dim in shape[1:])
    return False


def _is_head_parallel_prefill_task(node, module: IRModule, head_tasks: bool) -> bool:
    if node.metadata.get("kernel_program_kind") not in (None, "ordinary") or node_execution_mesh(node) is not None:
        return False
    tokens_per_call = module.metadata.get("tokens_per_call")
    if node.op in ("math.block_scaled_matmul", "nn.routed_bank_gate_up", "nn.routed_bank_down"):
        return node.attrs.get("activation_quantization") == "fp16_operands"
    if node.op == "nn.group_routes":
        return True
    if node.op == "nn.dsa_paged_attention":
        if module.metadata.get("floating_point_contract") == "strict":
            return False
        query = module.node_map[node.inputs[0]].type
        state = module.node_map[node.inputs[2]].type
        cache = (
            logical_type(next(value for _, value in state.fields))
            if hasattr(state, "fields") and not hasattr(state, "shape")
            else logical_type(state)
        )
        return (
            isinstance(query, TensorType)
            and isinstance(cache, TensorType)
            and getattr(cache.dtype, "elem_type", cache.dtype) == DType.FLOAT16
            and query.rank == 3
            and query.shape[0].is_fixed
            and query.shape[0].fixed_value >= 16
            and query.shape[0].fixed_value == tokens_per_call
            and query.shape[-1].is_fixed
            and (query.shape[-1].fixed_value * getattr(query.dtype, "lane_count", 1)) % 32 == 0
        )
    if node.op == "math.matmul":
        from flagmega.ir.formats.split_product import split_wmma_shape

        return head_tasks and split_wmma_shape(node, module) is not None
    if node.op == "nn.gdn_convolution":
        output = node.type.fields[0]
        return (head_tasks and not node.attrs.get("token_states") and not node.attrs["round_products"]
                and not node.attrs["round_before_activation"] and output.rank == 2 and output.shape[0].is_fixed
                and output.shape[1].is_fixed and output.shape[1].fixed_value % 256 == 0
                and output.shape[0].fixed_value >= 16)
    if node.op == "nn.rms_norm":
        value = module.node_map[node.inputs[0]].type
        return (isinstance(value, TensorType) and value.rank >= 2 and all(d.is_fixed for d in value.shape)
                and (head_tasks or value.shape[-1].fixed_value * getattr(value.dtype, "lane_count", 1) >= 1024)
                and value.shape[0].fixed_value == tokens_per_call)
    if node.op in ("nn.rope", ):
        value = module.node_map[node.inputs[0]].type
        return (head_tasks and isinstance(value, TensorType) and value.shape[0].is_fixed
                and value.shape[0].fixed_value >= 16 and value.shape[0].fixed_value == tokens_per_call)
    if node.op in ("nn.staged_routing",  ):
        value = module.node_map[node.inputs[0]].type
        return (isinstance(value, TensorType) and value.rank >= 2 and value.shape[0].is_fixed
                and value.shape[0].fixed_value >= 16 and value.shape[0].fixed_value == tokens_per_call)
    if (node.op in (*ELEMENTWISE_OP_NAMES, *_PREFILL_TRANSFORM_OPS)
            and isinstance(node.type, TensorType) and node.type.rank >= 2):
        rows = node.type.shape[0]
        return rows.is_fixed and rows.fixed_value >= 16 and rows.fixed_value == tokens_per_call
    return False


def _mark_head_parallel_prefill_tasks(module: IRModule) -> IRModule:
    tiles = tuple(
        _ordinary(node, dynamic=True) if _is_head_parallel_prefill_task(node, module, True) else node
        for node in module.nodes
    )
    return replace(module, nodes=tiles) if tiles != module.nodes else module


def _topology_free_prefill(module, catalog):
    if catalog is None:
        return module
    # Independent prefill tasks do not require an SM count or a wave
    # estimate. Keep topology-dependent decisions unchanged.
    prefill = {impl.contract["prefill_op"]: impl for impl in catalog.implementations
               if impl.facts.get("independent_prefill")}
    if not prefill:
        return module
    return replace(module, nodes=tuple(
        _ordinary(node, dynamic=True)
        if (node.op in prefill and node_execution_mesh(node) is None
            and node.metadata.get("kernel_program_kind") is None
            and prefill[node.op].prefill_task_work(node, module) is not None) else node
        for node in module.nodes
    ))


def _annotate_standalone_tasks(module, prefill, batched_q6_k, prefill_tasks, verify_tiles):
    def standalone(node):
        if prefill_tasks and _prefill_task_domain(node, module, verify=verify_tiles):
            return _ordinary(node, dynamic=True)
        impl = prefill.get(node.op)
        is_dynamic = (
            (impl is not None and impl.prefill_task_work(node, module) is not None)
            or (batched_q6_k and node.op == "math.block_scaled_matmul" and supports_batched_q6_k(
                logical_type(module.node_map[node.inputs[0]].type), logical_type(node.type), node.attrs))
            or _ragged_task_domain(node, module)
        )
        mesh = _DYNAMIC if is_dynamic else _STANDALONE_MESHES.get(node.op)
        if (
            mesh is None
            or node_execution_mesh(node) is not None
            or node.metadata.get("kernel_program_kind") is not None
        ):
            return node
        return with_execution_mesh(replace(node, metadata={**node.metadata, "kernel_program_kind": "ordinary"}), mesh)

    annotated = tuple(map(standalone, module.nodes))
    return replace(module, nodes=annotated) if annotated != module.nodes else module
