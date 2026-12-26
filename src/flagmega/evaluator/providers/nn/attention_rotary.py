# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for attention operators."""

from __future__ import annotations

from math import prod

from flagmega.abi.states.paged_attention import PagedAttentionState, _scalar_bool, _scalar_int
from flagmega.errors import EvaluationError
from flagmega.ir.core.model import TupleType
from flagmega.ir.ops.compute_profile import require_host_reference
from flagmega.ir.ops.nn.attention.attention_layout import require_decode_token, to_seq_head_dim
from flagmega.ir.ops.nn.attention.qkv_rope_with_cache import (
    _logical_attention_value,
    _logical_norm_parameter_value,
    _logical_rope_parameter_value,
    _normalize_and_rope_value,
    _permute_attention_value,
    _physical_attention_value,
)
from flagmega.ir.ops.tensors.unpack import unpack_physical
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import tensor_of


def evaluate_rotary_cache_table(cls, node, arguments, context):
    from flagmega.evaluator.math_ref.fp_emulation.rotary_cache import rotary_table
    return rotary_table(node.attrs["positions"], node.attrs["inverse_frequencies"],
                        node.attrs["attention_scaling"], node.attrs["output_dtype"])


def evaluate_rotary_embedding(cls, node, arguments, context):
    if node.attrs.get("math_mode") == "ggml":
        require_host_reference(node, key="math_mode", default="fast")
    reference = cls.reference.read(arguments)
    state = cls.state.read(arguments)
    sequence = int(reference.shape[0])
    legacy = isinstance(state, PagedAttentionState)
    if legacy:
        state.validate()
        if state.sequence_length + sequence > state.config.max_sequence_length:
            raise EvaluationError("RotaryEmbedding query positions exceed the configured paged cache capacity.")
        positions = context.torch.arange(state.sequence_length, state.sequence_length + sequence,
                                         device=reference.device)
    else:
        positions = state
    head_dim = int(node.attrs["head_dim"])
    lanes = tuple(node.attrs.get("output_lanes", ()))
    compact = node.attrs.get("compact", False)
    width = head_dim // (2 if compact else 1)
    shape = (sequence, *((1,) if legacy or node.attrs.get("broadcast_heads") else ()),
             width // prod(lanes), *lanes)
    caches = cls.cache.read(arguments)
    if caches:
        cache = caches[0].to(reference.device)
        if bool(((positions < 0) | (positions >= cache.shape[0])).any()):
            raise EvaluationError("RotaryEmbedding query positions exceed its precomputed cache.")
        selected = cache.index_select(0, positions)
        return selected[:, 0].reshape(shape), selected[:, 1].reshape(shape)
    positions = positions.float()
    indices = context.torch.arange(
        0,
        head_dim,
        2,
        dtype=context.torch.float32,
        device=reference.device,
    )
    if node.attrs.get("inverse_frequencies"):
        inverse_frequency = context.torch.tensor(node.attrs["inverse_frequencies"],
                                                 dtype=context.torch.float32, device=reference.device)
    elif node.attrs.get("math_mode", "fast") == "accurate":
        inverse_frequency = 1.0 / (float(node.attrs["theta"]) ** (indices / head_dim))
    else:
        inverse_frequency = float(node.attrs["theta"]) ** (-indices / head_dim)
    angles = context.torch.outer(positions, inverse_frequency)
    frequency = angles if compact else context.torch.cat((angles, angles), dim=-1)
    frequency = frequency.unsqueeze(1)
    scale = float(node.attrs["attention_scaling"])
    dtype = getattr(context.torch, node.attrs.get("output_dtype", "float32"))
    return ((frequency.cos() * scale).to(dtype).reshape(shape),
            (frequency.sin() * scale).to(dtype).reshape(shape))


def evaluate_qkv_rope_with_cache(cls, node, arguments, context):
    require_host_reference(node, key="norm_compute_profile")
    qkv = cls.qkv.read(arguments)
    if not isinstance(qkv, (tuple, list)) or len(qkv) != 3:
        raise EvaluationError("QKVRoPEWithCache expects three Q/K/V values.")
    qkv_type = context.types[cls.qkv.read(node.inputs)]
    if not isinstance(qkv_type, TupleType):
        raise EvaluationError("QKVRoPEWithCache qkv input has no tuple type.")
    cache_config = paged_attention_state_config_from_type(
        context.types[cls.state.read(node.inputs)]
    )
    qkv_layout = tuple(node.attrs["qkv_layout"])
    q_type, k_type, v_type = qkv_type.fields
    q_value = _logical_attention_value(
        qkv[0], q_type, cache_config.lanes, qkv_layout, "q"
    )
    k_value = _logical_attention_value(
        qkv[1], k_type, cache_config.lanes, qkv_layout, "k"
    )
    v_value = _logical_attention_value(
        qkv[2], v_type, cache_config.lanes, qkv_layout, "v"
    )
    q_scale = _logical_norm_parameter_value(
        cls.q_scale.read(arguments),
        context.types[cls.q_scale.read(node.inputs)],
        tensor_of(q_type).rank,
        int(node.attrs["q_axis"]),
        cache_config.lanes,
        qkv_layout,
        "q_scale",
    )
    q_bias = _logical_norm_parameter_value(
        cls.q_bias.read(arguments),
        context.types[cls.q_bias.read(node.inputs)],
        tensor_of(q_type).rank,
        int(node.attrs["q_axis"]),
        cache_config.lanes,
        qkv_layout,
        "q_bias",
    )
    k_scale = _logical_norm_parameter_value(
        cls.k_scale.read(arguments),
        context.types[cls.k_scale.read(node.inputs)],
        tensor_of(k_type).rank,
        int(node.attrs["k_axis"]),
        cache_config.lanes,
        qkv_layout,
        "k_scale",
    )
    k_bias = _logical_norm_parameter_value(
        cls.k_bias.read(arguments),
        context.types[cls.k_bias.read(node.inputs)],
        tensor_of(k_type).rank,
        int(node.attrs["k_axis"]),
        cache_config.lanes,
        qkv_layout,
        "k_bias",
    )
    cos = _logical_rope_parameter_value(
        cls.cos.read(arguments),
        context.types[cls.cos.read(node.inputs)],
        tensor_of(q_type).rank,
        cache_config.lanes,
        qkv_layout,
        "cos",
    )
    sin = _logical_rope_parameter_value(
        cls.sin.read(arguments),
        context.types[cls.sin.read(node.inputs)],
        tensor_of(q_type).rank,
        cache_config.lanes,
        qkv_layout,
        "sin",
    )
    q = _normalize_and_rope_value(
        q_value,
        cls.q_stats.read(arguments),
        q_scale,
        q_bias,
        cos,
        sin,
        axis=int(node.attrs["q_axis"]),
        epsilon=float(node.attrs["q_epsilon"]),
        use_mean=bool(node.attrs["q_use_mean"]),
        round_before_scale=bool(node.attrs.get("q_round_before_scale", False)),
        round_intermediates=bool(node.attrs.get("round_qk_intermediates", True)),
        rotary_dim=node.attrs.get("rotary_dim"),
        torch=context.torch,
    )
    k = _normalize_and_rope_value(
        k_value,
        cls.k_stats.read(arguments),
        k_scale,
        k_bias,
        cos,
        sin,
        axis=int(node.attrs["k_axis"]),
        epsilon=float(node.attrs["k_epsilon"]),
        use_mean=bool(node.attrs["k_use_mean"]),
        round_before_scale=bool(node.attrs.get("k_round_before_scale", False)),
        round_intermediates=bool(node.attrs.get("round_qk_intermediates", True)),
        rotary_dim=node.attrs.get("rotary_dim"),
        torch=context.torch,
    )
    q = _physical_attention_value(
        q, qkv_layout, tuple(node.attrs["attention_layout"]),
        None if "query_output_lanes" in node.attrs else cache_config.lanes,
    )
    k = _permute_attention_value(
        k, qkv_layout, tuple(node.attrs["attention_layout"])
    )
    v = _permute_attention_value(
        v_value, qkv_layout, tuple(node.attrs["attention_layout"])
    )
    state = cls.state.read(arguments)
    if not isinstance(state, PagedAttentionState):
        raise EvaluationError(
            "QKVRoPEWithCache state must evaluate to PagedAttentionState."
        )
    state.update(
        require_decode_token(
            to_seq_head_dim(k, tuple(node.attrs["attention_layout"])),
            operation="QKVRoPEWithCache key",
        ),
        cache_kind="key",
        layer_id=_scalar_int(cls.layer_id.read(arguments)),
        advance_sequence=False,
    )
    state.update(
        require_decode_token(
            to_seq_head_dim(v, tuple(node.attrs["attention_layout"])),
            operation="QKVRoPEWithCache value",
        ),
        cache_kind="value",
        layer_id=_scalar_int(cls.layer_id.read(arguments)),
        advance_sequence=_scalar_bool(cls.advance_sequence.read(arguments)),
    )
    return q, state


def evaluate_update_paged_attention_kv_cache(cls, node, arguments, context):
    slots = cls.slots.read(arguments)
    slots_type = tensor_of(context.types[cls.slots.read(node.inputs)])
    if isinstance(slots_type.dtype, VectorType):
        config = paged_attention_state_config_from_type(
            context.types[cls.state.read(node.inputs)]
        )
        if not config.is_ragged and slots_type.dtype.lanes != (config.lanes,):
            raise EvaluationError(
                "UpdatePagedAttentionKVCache slot vector lanes do not match "
                "the configured cache."
            )
        slots = unpack_physical(
            slots,
            slots_type.rank,
            slots_type.dtype.lanes,
            (tuple(node.attrs["layout"]).index("dim"),) * len(slots_type.dtype.lanes),
        )
    slots = to_seq_head_dim(slots, tuple(node.attrs["layout"]))
    state = cls.state.read(arguments)
    if not isinstance(state, PagedAttentionState):
        raise EvaluationError(
            "UpdatePagedAttentionKVCache state must evaluate to PagedAttentionState.")
    state.update(
        slots,
        cache_kind=str(node.attrs["cache_kind"]),
        layer_id=_scalar_int(cls.layer_id.read(arguments)),
        advance_sequence=_scalar_bool(cls.advance_sequence.read(arguments)),
    )
    return state


def evaluate_update_paged_attention_kv_cache_pair(cls, node, arguments, context):
    slots = cls.slots.read(arguments)
    slots_type = tensor_of(context.types[cls.slots.read(node.inputs)])
    layout = tuple(node.attrs["layout"])
    if isinstance(slots_type.dtype, VectorType):
        slots = unpack_physical(slots, slots_type.rank, slots_type.dtype.lanes,
                                (layout.index("dim"),) * len(slots_type.dtype.lanes))
    slots = to_seq_head_dim(slots, layout)
    state = cls.state.read(arguments)
    if not isinstance(state, PagedAttentionState):
        raise EvaluationError("UpdatePagedAttentionKVCachePair state must evaluate to PagedAttentionState.")
    dim = state.config.head_dim
    key, value = (slots, slots) if node.attrs.get("shared_kv", False) else (slots[..., :dim], slots[..., dim:])
    state.append(key, value,
                 layer_id=_scalar_int(cls.layer_id.read(arguments)),
                 advance_sequence=_scalar_bool(cls.advance_sequence.read(arguments)))
    return state
