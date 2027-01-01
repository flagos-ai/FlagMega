# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build rotary embeddings and sequence-aware attention graphs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from flagmega.compiler.core.importer.blocks.ffn import linear_projection
from flagmega.compiler.core.importer.blocks.norm import rms_norm
from flagmega.ir import (
    PURE,
    DType,
    F,
    IRBuilder,
    TupleType,
    VectorType,
    effect,
    tensor_type,
)
from flagmega.ir.functional import construction_scope
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type


class AttentionGeometry(Protocol):
    hidden_size: int
    head_dim: int
    num_attention_heads: int
    num_key_value_heads: int
    rope_theta: float
    epsilon: float

    @property
    def query_size(self) -> int: ...

    @property
    def kv_size(self) -> int: ...


def build_rotary_embedding(builder, *, prefix, value, config, positions=None, state=None, inverse_frequencies=()):
    """Token-step position embeddings shared by all decoder invocations."""
    def node_id(suffix):
        return f"{prefix}_{suffix}" if prefix else suffix

    tokens = value.type.shape[0]
    rotary_type = tensor_type(DType.FLOAT32, (tokens, 1, config.head_dim))
    attrs = {
        "head_dim": config.head_dim,
        "theta": config.rope_theta,
        "attention_scaling": 1.0,
        **({"inverse_frequencies": tuple(inverse_frequencies)} if inverse_frequencies else {}),
    }
    if state is not None:
        # Legacy decode-1 reads positions from the non-ragged paged state: the
        # state-based rotary family the C++ CPU backend lowers. The ragged route
        # instead passes explicit per-token positions and broadcasts heads.
        inputs = [value, state]
        rotary_effect = effect("read", "paged_attention_kv_cache")
    else:
        inputs = [value, positions]
        attrs["broadcast_heads"] = True
        rotary_effect = PURE
    rotary = builder.call(
        "nn.rotary_embedding",
        inputs,
        TupleType((rotary_type, rotary_type)),
        id=node_id("rotary_embedding"),
        effect=rotary_effect,
        attrs=attrs,
    )
    cosine = builder.call(
        "builtin.get_item",
        [rotary],
        rotary_type,
        id=node_id("rotary_cos"),
        attrs={"index": 0},
    )
    sine = builder.call(
        "builtin.get_item",
        [rotary],
        rotary_type,
        id=node_id("rotary_sin"),
        attrs={"index": 1},
    )
    return cosine, sine


def build_paged_attention(
    builder: IRBuilder,
    *,
    prefix: str,
    value,
    state,
    q_weight,
    k_weight,
    v_weight,
    q_norm_weight,
    k_norm_weight,
    output_weight,
    layer_id,
    config: AttentionGeometry,
    output_id: str | None = None,
    updated_state_id: str | None = None,
    position_embeddings=None,
    positions=None,
    advance_sequence=None,
    inverse_frequencies=(),
    encodings: Mapping[str, str | None] | None = None,
):
    """Build nncase's QKV/RoPE/cache/PagedAttention/O-projection boundaries.

    ``encodings`` names the native GGUF encoding of the ``query``, ``key``,
    ``value`` and ``output`` projections; ``None`` entries are dense BF16 matrices.
    """

    def node_id(suffix: str) -> str:
        return f"{prefix}_{suffix}" if prefix else suffix

    tokens = value.type.shape[0]
    # A fixed token extent (legacy decode-1) must be stored as a plain int in
    # reshape shape attributes to match the canonical op form; the ragged
    # DimVar stays dynamic and is left untouched.
    if getattr(tokens, "is_fixed", False):
        tokens = tokens.fixed_value

    def projection(role: str, weight, heads: int):
        flat = linear_projection(
            builder, value, weight, None if encodings is None else encodings[role],
            node_id=node_id(f"{role}_flat"),
            output_type=tensor_type(DType.BFLOAT16, (tokens, heads * config.head_dim)),
        )
        return builder.call(
            "tensors.reshape", [flat],
            tensor_type(DType.BFLOAT16, (tokens, heads, config.head_dim)),
            id=node_id(role), attrs={"shape": (tokens, heads, config.head_dim)},
        )

    query = projection("query", q_weight, config.num_attention_heads)
    key = projection("key", k_weight, config.num_key_value_heads)
    value_slots = projection("value", v_weight, config.num_key_value_heads)
    if q_norm_weight is not None:
        query = rms_norm(
            builder, query, q_norm_weight, query.type, epsilon=config.epsilon, name=node_id("query_norm"),
        )
    if k_norm_weight is not None:
        key = rms_norm(
            builder, key, k_norm_weight, key.type, epsilon=config.epsilon, name=node_id("key_norm"),
        )
    cosine, sine = (
        build_rotary_embedding(builder, prefix=prefix, value=value, positions=positions, config=config,
                                inverse_frequencies=inverse_frequencies)
        if position_embeddings is None else position_embeddings
    )
    cache_config = paged_attention_state_config_from_type(state.type)
    attention_layout = ("seq", "head", "dim")
    with construction_scope(builder):
        query = apply_rotary(query, cosine, sine, name=node_id("query_rope"))
        key = apply_rotary(key, cosine, sine, name=node_id("key_rope"))
        packed_query, packed_key, packed_value = (
            vectorize_storage(tensor, cache_config.lanes, name=node_id(f"{role}_cache_pack"))
            for role, tensor in (("query", query), ("key", key), ("value", value_slots))
        )
    do_not_advance = builder.call(
        "builtin.scalar_const",
        [],
        tensor_type(DType.BOOL, []),
        id=node_id("key_do_not_advance"),
        attrs={"value": False},
    )
    key_state = builder.call(
        "nn.update_paged_attention_kv_cache",
        [packed_key, state, layer_id, do_not_advance],
        state.type,
        id=node_id("key_cache_update"),
        effect=effect("read_write", "paged_attention_kv_cache"),
        attrs={"cache_kind": "key", "layout": attention_layout},
    )
    updated_state = builder.call(
        "nn.update_paged_attention_kv_cache",
        [packed_value, key_state, layer_id, do_not_advance if advance_sequence is None else advance_sequence],
        state.type,
        id=updated_state_id or node_id("value_cache_update"),
        effect=effect("read_write", "paged_attention_kv_cache"),
        attrs={"cache_kind": "value", "layout": attention_layout},
    )
    attended = builder.call(
        "nn.paged_attention",
        [packed_query, updated_state, layer_id],
        packed_query.type,
        id=node_id("paged_attention"),
        effect=effect("read", "paged_attention_kv_cache"),
        attrs={
            "scale": config.head_dim ** -0.5,
            "layout": attention_layout,
            "hidden_size": config.query_size,
        },
    )
    with construction_scope(builder):
        attended = scalar_storage(attended, name=node_id("paged_attention_unpacked"))
    merged = builder.call(
        "tensors.reshape",
        [attended],
        tensor_type(DType.BFLOAT16, (tokens, config.query_size)),
        id=node_id("attention_merged"),
        attrs={"shape": (tokens, config.query_size)},
    )
    output = linear_projection(
        builder,
        merged,
        output_weight,
        None if encodings is None else encodings["output"],
        node_id=output_id or node_id("attention_output"),
        output_type=tensor_type(DType.BFLOAT16, (tokens, config.hidden_size)),
    )
    return output, updated_state

def vectorize_storage(value, lanes, *, axis=-1, name=None):
    if axis not in (-1, value.type.rank - 1):
        raise ValueError("Vector storage requires the contiguous feature axis.")
    if lanes == 1:
        return value
    return F.tensors.repack(value, dtype=VectorType(value.type.dtype, (lanes,)), name=name)


def scalar_storage(value, *, axis=-1, name=None):
    if axis not in (-1, value.type.rank - 1):
        raise ValueError("Scalar storage requires the contiguous feature axis.")
    if not isinstance(value.type.dtype, VectorType):
        return value
    return F.tensors.repack(value, dtype=value.type.dtype.elem_type, name=name)


def apply_rotary(value, cosine, sine, *, rotary_dim=None, name=None, metadata=None):
    """Apply a split-half rotary table to the leading features in FP32."""
    head_dim = value.type.shape[-1].fixed_value
    extent = head_dim if rotary_dim is None else rotary_dim
    if extent <= 0 or extent % 2 or extent > head_dim:
        raise ValueError("Rotary features must be positive, even and fit within a head.")

    def part(tensor, start, stop):
        return F.tensors.slice(tensor, starts=(start,), ends=(stop,), axes=(-1,))

    left = F.tensors.cast(part(value, 0, extent // 2), DType.FLOAT32)
    right = F.tensors.cast(part(value, extent // 2, extent), DType.FLOAT32)
    prefix = F.tensors.concat(left, right, axis=-1)
    rotated = F.tensors.concat(F.math.scale(right, scale=-1), left, axis=-1)

    def table(tensor):
        tensor = F.tensors.cast(tensor, DType.FLOAT32)
        if tensor.type.rank == 2:
            tensor = F.tensors.reshape(tensor, (tensor.type.shape[0], 1, extent))
        return F.tensors.broadcast_to(tensor, shape=prefix.type.shape)

    result = F.math.add(F.math.mul(prefix, table(cosine)), F.math.mul(rotated, table(sine)))
    if extent == head_dim:
        return F.tensors.cast(result, value.type.dtype, name=name, metadata=metadata)
    return F.tensors.concat(F.tensors.cast(result, value.type.dtype), part(value, extent, head_dim),
                            axis=-1, name=name, metadata=metadata)
