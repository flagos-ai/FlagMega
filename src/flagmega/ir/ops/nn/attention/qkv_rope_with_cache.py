# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Q/K normalization apply, RoPE, layout conversion, and KV-cache update."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import DistributedType, DType, Effect, IRType, Node, TensorType, TupleType, effect
from flagmega.ir.ops.compute_profile import normalize_compute_profile, verify_complete_f32
from flagmega.ir.ops.core import (
    OpCost,
    OpCostFactors,
    OpDefinition,
    ParameterKind,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_elements,
    tensor_nbytes,
)
from flagmega.ir.ops.nn.attention.attention_layout import normalize_attention_layout
from flagmega.ir.ops.nn.attention.qkv_rope_types import (
    _infer_norm_apply,
    _infer_rope,
    _logical_attention_node,
    _logical_norm_parameter_node,
    _logical_rope_parameter_node,
    _transform_attention_layout_type,
)
from flagmega.ir.ops.nn.attention.qkv_rope_values import _logical_attention_value as _logical_attention_value
from flagmega.ir.ops.nn.attention.qkv_rope_values import _logical_norm_parameter_value as _logical_norm_parameter_value
from flagmega.ir.ops.nn.attention.qkv_rope_values import _logical_rope_parameter_value as _logical_rope_parameter_value
from flagmega.ir.ops.nn.attention.qkv_rope_values import _normalize_and_rope_value as _normalize_and_rope_value
from flagmega.ir.ops.nn.attention.qkv_rope_values import _permute_attention_value as _permute_attention_value
from flagmega.ir.ops.nn.attention.qkv_rope_values import _physical_attention_value as _physical_attention_value
from flagmega.ir.ops.nn.attention.rope import RoPE
from flagmega.ir.ops.nn.attention.update_paged_attention_kv_cache import UpdatePagedAttentionKVCache
from flagmega.ir.ops.nn.norm.norm_stats import _local_cost_tensor
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import has_dtype, has_rank, is_ref, is_tensor, is_tuple


@op_definition(
    "nn.qkv_rope_with_cache",
    namespace="nn",
    functional_name="qkv_rope_with_cache",
    display_name="NN.QKVRoPEWithCache",
)
class QKVRoPEWithCache(OpDefinition):
    """Apply materialized Q/K statistics without hiding any normalization reduction."""

    qkv = input_parameter(is_tuple())
    q_scale = input_parameter(is_tensor())
    k_scale = input_parameter(is_tensor())
    q_bias = input_parameter(is_tensor())
    k_bias = input_parameter(is_tensor())
    cos = input_parameter(is_tensor())
    sin = input_parameter(is_tensor())
    state = input_parameter(
        is_ref(), parameter_kind=ParameterKind.ATTRIBUTE,
        memory_effect=MemoryEffect.CHIP_READ_WRITE.partitioned_by_argument(8),
    )
    layer_id = input_parameter(
        is_tensor() & has_rank(0) & has_dtype(DType.INT32),
        parameter_kind=ParameterKind.ATTRIBUTE,
    )
    advance_sequence = input_parameter(
        is_tensor() & has_rank(0) & has_dtype(DType.BOOL),
        parameter_kind=ParameterKind.ATTRIBUTE,
    )
    q_stats = input_parameter(is_tensor())
    k_stats = input_parameter(is_tensor())
    q_axis = attribute_parameter()
    q_epsilon = attribute_parameter()
    q_use_mean = attribute_parameter()
    q_round_before_scale = attribute_parameter(default=False)
    k_axis = attribute_parameter()
    k_epsilon = attribute_parameter()
    k_use_mean = attribute_parameter()
    k_round_before_scale = attribute_parameter(default=False)
    # Controls the normalization boundary, not RoPE's internal FP32 arithmetic.
    round_qk_intermediates = attribute_parameter(default=True)
    rotary_dim = attribute_parameter(default=None)
    qkv_layout = attribute_parameter()
    attention_layout = attribute_parameter()
    norm_compute_profile = attribute_parameter(default="default")
    query_output_lanes = attribute_parameter(default=None)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        profile = normalize_compute_profile(
            attrs, "QKVRoPEWithCache", key="norm_compute_profile", supported="ggml_f32_v1"
        )
        output_lanes = attrs["query_output_lanes"]
        if output_lanes is not None and (not isinstance(output_lanes, (tuple, list)) or output_lanes):
            raise IRSchemaError("QKVRoPEWithCache query_output_lanes must be None or empty for scalar output.")
        if profile and (output_lanes is None or attrs["q_use_mean"] or attrs["k_use_mean"]):
            raise IRSchemaError("QKVRoPEWithCache ggml_f32_v1 requires RMS normalization and scalar query output.")
        q_axis = attrs["q_axis"]
        k_axis = attrs["k_axis"]
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (q_axis, k_axis)
        ):
            raise IRSchemaError("QKVRoPEWithCache normalization axes must be integers.")
        q_epsilon = float(attrs["q_epsilon"])
        k_epsilon = float(attrs["k_epsilon"])
        if q_epsilon <= 0 or k_epsilon <= 0:
            raise IRSchemaError("QKVRoPEWithCache epsilon values must be positive.")
        if any(not isinstance(attrs[f"{prefix}_round_before_scale"], bool) for prefix in ("q", "k")):
            raise IRSchemaError("QKVRoPEWithCache rounding policies must be boolean.")
        if not isinstance(attrs["round_qk_intermediates"], bool):
            raise IRSchemaError("QKVRoPEWithCache intermediate rounding policy must be boolean.")
        return {
            **profile,
            **({"query_output_lanes": ()} if output_lanes is not None else {}),
            **RoPE.normalize_attrs({"rotary_dim": attrs["rotary_dim"]}),
            **({"round_qk_intermediates": False} if not attrs["round_qk_intermediates"] else {}),
            "q_axis": q_axis,
            "q_epsilon": q_epsilon,
            "q_use_mean": bool(attrs["q_use_mean"]),
            "q_round_before_scale": attrs["q_round_before_scale"],
            "k_axis": k_axis,
            "k_epsilon": k_epsilon,
            "k_use_mean": bool(attrs["k_use_mean"]),
            "k_round_before_scale": attrs["k_round_before_scale"],
            "qkv_layout": normalize_attention_layout(attrs["qkv_layout"]),
            "attention_layout": normalize_attention_layout(
                attrs["attention_layout"]
            ),
        }

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        qkv_type = cls.qkv.type_of(inputs)
        if len(qkv_type.fields) != 3 or not all(
            isinstance(field, (TensorType, DistributedType))
            for field in qkv_type.fields
        ):
            raise IRSchemaError(
                "QKVRoPEWithCache qkv must be a tuple of three tensor values."
            )
        cache_config = paged_attention_state_config_from_type(
            cls.state.type_of(inputs)
        )
        if cache_config.is_ragged and not cache_config.is_singleton_ragged:
            raise IRSchemaError("Ragged QKVRoPEWithCache requires one sequence and one token.")
        profile = attrs.get("norm_compute_profile", "default")
        if profile != "default":
            if cache_config.cache_dtype != DType.FLOAT16:
                raise IRSchemaError("QKVRoPEWithCache ggml_f32_v1 requires F16 cache storage.")
            for field in qkv_type.fields:
                verify_complete_f32(field, "QKVRoPEWithCache")
                if tensor_of(field).rank != 3 or tensor_of(field).shape[
                    tuple(attrs["qkv_layout"]).index("seq")
                ].value not in range(1, 9):
                    raise IRSchemaError("QKVRoPEWithCache ggml_f32_v1 requires one to eight query tokens.")
            head_axis = tuple(attrs["qkv_layout"]).index("head")
            dim_axis = tuple(attrs["qkv_layout"]).index("dim")
            seq_axis = tuple(attrs["qkv_layout"]).index("seq")
            tensors = tuple(tensor_of(field) for field in qkv_type.fields)
            if (len({value.shape[seq_axis].value for value in tensors}) != 1
                    or any(value.shape[dim_axis].value != cache_config.head_dim for value in tensors)
                    or any(value.shape[head_axis].value != cache_config.num_kv_heads for value in tensors[1:])
                    or tensors[0].shape[head_axis].fixed_value % cache_config.num_kv_heads):
                raise IRSchemaError("QKVRoPEWithCache Q/K/V heads must match the configured F16 cache.")
            for parameter in (cls.cos, cls.sin):
                verify_complete_f32(parameter.type_of(inputs), "QKVRoPEWithCache")
        q, k, v = (
            Node(f"__qkv_field_{index}", "builtin.var", (), field)
            for index, field in enumerate(qkv_type.fields)
        )
        qkv_layout = tuple(attrs["qkv_layout"])
        attention_layout = tuple(attrs["attention_layout"])
        q = _logical_attention_node(q, cache_config.lanes, qkv_layout, "q")
        k = _logical_attention_node(k, cache_config.lanes, qkv_layout, "k")
        v = _logical_attention_node(v, cache_config.lanes, qkv_layout, "v")
        q_scale = _logical_norm_parameter_node(
            cls.q_scale.read(inputs), q, int(attrs["q_axis"]),
            cache_config.lanes, qkv_layout, "q_scale",
        )
        k_scale = _logical_norm_parameter_node(
            cls.k_scale.read(inputs), k, int(attrs["k_axis"]),
            cache_config.lanes, qkv_layout, "k_scale",
        )
        q_bias = _logical_norm_parameter_node(
            cls.q_bias.read(inputs), q, int(attrs["q_axis"]),
            cache_config.lanes, qkv_layout, "q_bias",
        )
        k_bias = _logical_norm_parameter_node(
            cls.k_bias.read(inputs), k, int(attrs["k_axis"]),
            cache_config.lanes, qkv_layout, "k_bias",
        )
        cos = _logical_rope_parameter_node(
            cls.cos.read(inputs), q, cache_config.lanes, qkv_layout, "cos"
        )
        sin = _logical_rope_parameter_node(
            cls.sin.read(inputs), q, cache_config.lanes, qkv_layout, "sin"
        )
        state = cls.state.read(inputs)
        layer_id = cls.layer_id.read(inputs)
        advance = cls.advance_sequence.read(inputs)

        q_norm = _infer_norm_apply(
            q,
            cls.q_stats.read(inputs),
            q_scale,
            q_bias,
            axis=int(attrs["q_axis"]),
            epsilon=float(attrs["q_epsilon"]),
            use_mean=bool(attrs["q_use_mean"]),
            prefix="q",
            compute_profile=profile,
        )
        k_norm = _infer_norm_apply(
            k,
            cls.k_stats.read(inputs),
            k_scale,
            k_bias,
            axis=int(attrs["k_axis"]),
            epsilon=float(attrs["k_epsilon"]),
            use_mean=bool(attrs["k_use_mean"]),
            prefix="k",
            compute_profile=profile,
        )
        q_rope = _infer_rope(q_norm, cos, sin, "q", attrs.get("rotary_dim"))
        k_rope = _infer_rope(k_norm, cos, sin, "k", attrs.get("rotary_dim"))
        q_output = _transform_attention_layout_type(
            q_rope.type,
            qkv_layout,
            attention_layout,
            None if "query_output_lanes" in attrs else cache_config.lanes,
        )
        k_slots_type = _transform_attention_layout_type(
            k_rope.type,
            qkv_layout,
            attention_layout,
            cache_config.lanes,
        )
        v_slots_type = _transform_attention_layout_type(
            v.type,
            qkv_layout,
            attention_layout,
            cache_config.lanes,
        )
        false_advance = Node(
            "__qkv_key_advance",
            "builtin.scalar_const",
            (),
            advance.type,
            attrs={"value": False},
        )
        key_slots = Node("__qkv_key_slots", "builtin.var", (), k_slots_type)
        key_state_type = UpdatePagedAttentionKVCache.infer_type(
            (key_slots, state, layer_id, false_advance),
            {
                "cache_kind": "key",
                "layout": attrs["attention_layout"],
            },
        )
        key_state = Node("__qkv_key_state", "builtin.var", (), key_state_type)
        value_slots = Node("__qkv_value_slots", "builtin.var", (), v_slots_type)
        value_state_type = UpdatePagedAttentionKVCache.infer_type(
            (value_slots, key_state, layer_id, advance),
            {
                "cache_kind": "value",
                "layout": attrs["attention_layout"],
            },
        )
        return TupleType((q_output, value_state_type))

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        return effect("read_write", "paged_attention_kv_cache")

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        output = node.type.fields[0] if isinstance(node.type, TupleType) else None
        elements = tensor_elements(output) if output is not None else None
        size = tensor_nbytes(output) if output is not None else None
        return OpCost(
            flops=None if elements is None else elements * 9,
            bytes_read=None if size is None else size * 4,
            bytes_written=size,
            notes=("qk-normalization-apply-rope-cache-update",),
        )

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        qkv = cls.qkv.type_of(inputs)
        tensors = tuple(_local_cost_tensor(field) for field in qkv.fields)
        sizes = tuple(tensor_nbytes(tensor) for tensor in tensors)
        counts = tuple(tensor_elements(tensor) for tensor in tensors)
        stats = tuple(_local_cost_tensor(parameter.type_of(inputs)) for parameter in (cls.q_stats, cls.k_stats))
        stats_sizes = tuple(tensor_nbytes(tensor) for tensor in stats)
        if any(value is None for value in (*sizes, *counts, *stats_sizes)):
            return None
        operations = 0
        parameter_bytes = 0
        for role, count, stat in zip(("q", "k"), counts[:2], stats, strict=True):
            components = 2 if attrs[f"{role}_use_mean"] else 1
            outer = tensor_elements(stat) // components
            operations += count * 11 + outer * (7 if components == 2 else 3)
            for name in (f"{role}_scale", f"{role}_bias", "cos", "sin"):
                dtype = tensor_of(getattr(cls, name).type_of(inputs)).dtype
                parameter_bytes += (
                    count
                    * (dtype.itemsize // getattr(dtype, "lane_count", 1))
                    * (2 if name.endswith(("scale", "bias")) else 1)
                )
        return OpCostFactors(
            elementwise_operations=operations,
            block_local_memory_load_bytes=sum(sizes) + sum(sizes[:2]) + sum(stats_sizes) + parameter_bytes + 8,
            chip_global_memory_store_bytes=sum(sizes) + 12,
        )


__all__ = ["QKVRoPEWithCache"]
