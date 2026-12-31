# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select sparse attention blocks by query and block-key similarity."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import PURE, DistributedType, RefType, TensorType, effect, tensor_type
from flagmega.ir.ops.core import (
    OpDefinition,
    ParameterKind,
    attribute_parameter,
    input_parameter,
    op_definition,
    variadic_input_parameter,
)
from flagmega.ir.ops.tensors.quantize import dense_tensor
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_ir_type, tensor_of
from flagmega.ir.types.type_pattern import is_ref

_FLOATS = {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32}


@op_definition("nn.sparse_index_select", namespace="nn", functional_name="sparse_index_select")
class SparseIndexSelect(OpDefinition):
    distribution_strategy = "type_inference"
    supports_broadcast_lifting = False
    query = input_parameter(dense_tensor)
    block_keys = input_parameter(dense_tensor | is_ref())
    auxiliaries = variadic_input_parameter(
        dense_tensor, parameter_kind=ParameterKind.ATTRIBUTE, memory_effect=MemoryEffect.READ,
    )
    topk = attribute_parameter()
    pool_size = attribute_parameter(default=1)
    tail = attribute_parameter(default=False)
    epsilon = attribute_parameter(default=1e-6)
    rotary_dim = attribute_parameter(default=None)
    theta = attribute_parameter(default=10000.0)
    query_block = attribute_parameter(default=1)

    @classmethod
    def supports_standalone_task_domain(cls, node, module) -> bool:
        return not isinstance(module.node_map[node.inputs[1]].type, RefType)

    @classmethod
    def infer_effect(cls, inputs, attrs):
        storage = inputs[1].type
        if not isinstance(storage, RefType):
            return PURE
        domain = "dsa_indexer_state" if storage.name == "dsa_indexer_state" else "paged_attention_kv_cache"
        return effect("read", domain)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if type(attrs["topk"]) is not int or attrs["topk"] <= 0:
            raise IRSchemaError("Sparse index selection topk must be a positive integer.")
        if any(type(attrs[key]) is not int or attrs[key] <= 0 for key in ("pool_size", "query_block")):
            raise IRSchemaError("Sparse selection pool size and query block must be positive integers.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        raw_query, keys = (node.type for node in inputs[:2])
        query = tensor_of(raw_query)
        placement = raw_query.placement if isinstance(raw_query, DistributedType) else None
        if isinstance(raw_query, DistributedType) and not all_broadcast(raw_query):
            raise IRSchemaError("Sparse selection requires replicated queries.")
        if isinstance(keys, RefType):
            if query.rank != 3 or query.dtype not in _FLOATS or len(inputs) not in {4, 6}:
                raise IRSchemaError("Cached sparse selection requires rank-three queries and cache operands.")
            layer = inputs[2].type
            if not isinstance(layer, TensorType) or layer.rank != 0 or layer.dtype != DType.INT32:
                raise IRSchemaError("Cached sparse selection requires a scalar integer layer id.")
            for aux in inputs[3:]:
                if isinstance(aux.type, DistributedType):
                    if not all_broadcast(aux.type) or (placement is not None and aux.type.placement != placement):
                        raise IRSchemaError("Cached sparse selection auxiliaries must match query placement.")
                    placement = aux.type.placement
            width = attrs["topk"] + (attrs["pool_size"] - 1 if attrs["tail"] else 0)
            result = tensor_type(DType.INT32, (query.shape[0], width))
            return broadcast_ir_type(result, placement) if placement is not None else result
        raw_keys = keys
        keys = tensor_of(raw_keys)
        if isinstance(raw_keys, DistributedType):
            if not all_broadcast(raw_keys) or (placement is not None and raw_keys.placement != placement):
                raise IRSchemaError("Sparse selection requires replicated block keys.")
            placement = raw_keys.placement
        if (query.rank not in {2, 3} or keys.rank not in {2, 3}
                or query.dtype not in _FLOATS or keys.dtype not in _FLOATS):
            raise IRSchemaError("Sparse selection expects floating-point queries and block keys.")
        if query.shape[-1] != keys.shape[-1]:
            raise IRSchemaError("Sparse selection query and key feature dimensions must match.")
        if len(inputs) != keys.rank:
            raise IRSchemaError("Batched block keys require exactly one query_start_loc operand.")
        if keys.rank == 3:
            raw_offsets = inputs[2].type
            if isinstance(raw_offsets, DistributedType):
                if not all_broadcast(raw_offsets) or (placement is not None and raw_offsets.placement != placement):
                    raise IRSchemaError("Sparse selection query_start_loc must match placement.")
                placement = raw_offsets.placement
            offsets = tensor_of(raw_offsets)
            if offsets.rank != 1 or offsets.dtype not in (DType.INT32, DType.INT64):
                raise IRSchemaError("Sparse selection query_start_loc must be a vector of integer offsets.")
        blocks = keys.shape[-2]
        if blocks.maximum is not None and attrs["topk"] > blocks.maximum:
            raise IRSchemaError("Sparse selection topk exceeds the block count.")
        result = tensor_type(DType.INT32, (*query.shape[:-1], attrs["topk"]))
        return broadcast_ir_type(result, placement) if placement is not None else result
