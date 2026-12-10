# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Batch-one gated attention with Q/K RMS normalization and paged state."""

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, tensor_of
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.model import DType, DistributedType, TupleType, effect, tensor_type
from flagmega.ir.ops.core import OpCost, OpDefinition, ParameterKind, input_parameter, op_definition
from flagmega.ir.type_pattern import has_dtype, has_rank, is_ref, is_tensor

from ._paged_attention_state import paged_attention_state_config_from_type
from .paged_attention import paged_attention_scalar_value
from .qwen3_paged_attention import _scalar_bool, _scalar_int
from .rope import RoPE

def operands_for_rows(rows: int):
    if type(rows) is not int or not 1 <= rows <= 6:
        raise IRSchemaError("Fused GQA requires a static query chunk of one to six rows.")
    return {
        "query": (DType.BFLOAT16, (rows, 24, 256)),
        "gate": (DType.BFLOAT16, (rows, 24, 256)),
        "key": (DType.BFLOAT16, (rows, 4, 256)),
        "value": (DType.BFLOAT16, (rows, 4, 256)),
        "query_weight": (DType.FLOAT32, (256,)),
        "key_weight": (DType.FLOAT32, (256,)),
        "cosine": (DType.FLOAT32, (rows, 1, 64)),
        "sine": (DType.FLOAT32, (rows, 1, 64)),
    }


OPERANDS = operands_for_rows(1)


@op_definition("nn.gqa_decode_attn", namespace="nn", functional_name="gqa_decode_attn",
               display_name="NN.GQADecodeAttention")
class GqaDecodeAttention(OpDefinition):
    query = input_parameter(is_tensor())
    gate = input_parameter(is_tensor())
    key = input_parameter(is_tensor())
    value = input_parameter(is_tensor())
    query_weight = input_parameter(is_tensor())
    key_weight = input_parameter(is_tensor())
    cosine = input_parameter(is_tensor())
    sine = input_parameter(is_tensor())
    state = input_parameter(is_ref(), parameter_kind=ParameterKind.ATTRIBUTE,
                            memory_effect=MemoryEffect.CHIP_READ_WRITE.partitioned_by_argument(9))
    layer_id = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.INT32),
                               parameter_kind=ParameterKind.ATTRIBUTE)
    advance_sequence = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.BOOL),
                                       parameter_kind=ParameterKind.ATTRIBUTE)

    @classmethod
    def infer_type(cls, inputs, attrs):
        query = tensor_of(cls.query.type_of(inputs))
        rows = getattr(query.shape[0], "value", None) if query.rank else None
        for node, (dtype, shape) in zip(inputs[:8], operands_for_rows(rows).values(), strict=True):
            if tensor_of(node.type) != tensor_type(dtype, shape):
                raise IRSchemaError(f"Fused GQA requires {dtype.value} {shape} for {node.id}.")
            if isinstance(node.type, DistributedType) and not all_broadcast(node.type):
                raise IRSchemaError("Fused GQA requires complete chip-local operands.")
        state_type = cls.state.type_of(inputs)
        config = paged_attention_state_config_from_type(state_type)
        if (config.num_kv_heads, config.head_dim, config.block_size, config.lanes, config.cache_dtype) != (
                4, 256, 256, 8, DType.BFLOAT16):
            raise IRSchemaError("Fused GQA cache must use BF16 vec8 and [page, layer, K/V, 256, 4, 256] geometry.")
        return TupleType((cls.query.type_of(inputs), state_type))

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return effect("read_write", "paged_attention_kv_cache")

    @classmethod
    def evaluate(cls, node, arguments, context):
        query, gate, key, value, q_weight, k_weight, cosine, sine, state, layer, advance = arguments

        def norm_rope(x, weight):
            wide = x.float()
            norm = (wide * context.torch.rsqrt(wide.square().mean(-1, keepdim=True) + 1e-6)
                    * weight).to(x.dtype)
            return RoPE.apply_rotary(norm, cosine, sine, 64, context.torch)

        query = norm_rope(query, q_weight)
        state.append(norm_rope(key, k_weight), value, layer_id=_scalar_int(layer), advance_sequence=_scalar_bool(advance))
        # Decode-1 keeps its legacy evaluator rounding. Multi-row decode uses FP32 online softmax and PV.
        attended = paged_attention_scalar_value(
            query, tensor_type(DType.BFLOAT16, tuple(query.shape)), state, layer,
            scale=0.0625, layout=("seq", "head", "dim"), context=context,
            probability_rounding="normalized" if query.shape[0] == 1 else "none",
        )
        return (attended.to(gate.dtype) * gate.float().sigmoid().to(gate.dtype)), state

    @classmethod
    def cost(cls, node):
        return OpCost(notes=("batch-one-fused-paged-gqa",))
