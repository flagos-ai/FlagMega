# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build rotary embeddings and sequence-aware attention graphs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from flagmega.importer.blocks.ffn import linear_projection
from flagmega.importer.blocks.norm import rms_norm
from flagmega.ir import (
    PURE,
    DType,
    IRBuilder,
    NoneType,
    TupleType,
    effect,
    tensor_type,
)
from flagmega.ir.ops.tensors.pack import Pack
from flagmega.ir.ops.tensors.unpack import Unpack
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

    if encodings is None:
        def transpose_weight(role: str, weight, output_size: int):
            return builder.call(
                "tensors.permute",
                [weight],
                tensor_type(DType.BFLOAT16, (config.hidden_size, output_size)),
                id=node_id(f"{role}_weight_kn"),
                attrs={"axes": (1, 0)},
            )

        q_weight_kn = transpose_weight("q", q_weight, config.query_size)
        k_weight_kn = transpose_weight("k", k_weight, config.kv_size)
        v_weight_kn = transpose_weight("v", v_weight, config.kv_size)
        none = builder.call("builtin.none", [], NoneType(), id=node_id("qkv_none"))
        projected_type = TupleType((
            tensor_type(DType.BFLOAT16, (tokens, config.query_size)),
            tensor_type(DType.BFLOAT16, (tokens, config.kv_size)),
            tensor_type(DType.BFLOAT16, (tokens, config.kv_size)),
        ))
        projected = builder.call(
            "nn.qkv_parallel_linear",
            [
                value,
                q_weight_kn,
                k_weight_kn,
                v_weight_kn,
                none,
                none,
                none,
                none,
                none,
                none,
                none,
                none,
                none,
            ],
            projected_type,
            id=node_id("qkv_projection"),
            attrs={
                "num_heads": config.num_attention_heads,
                "num_kv_heads": config.num_key_value_heads,
                "output_data_type": DType.BFLOAT16.value,
            },
        )

        def projection(role: str, index: int, heads: int):
            flat = builder.call(
                "builtin.get_item",
                [projected],
                projected_type.fields[index],
                id=node_id(f"{role}_flat"),
                attrs={"index": index},
            )
            return builder.call(
                "tensors.reshape",
                [flat],
                tensor_type(DType.BFLOAT16, (tokens, heads, config.head_dim)),
                id=node_id(role),
                attrs={"shape": (tokens, heads, config.head_dim)},
            )

        query = projection("query", 0, config.num_attention_heads)
        key = projection("key", 1, config.num_key_value_heads)
        value_slots = projection("value", 2, config.num_key_value_heads)
    else:

        def projection(role: str, weight, heads: int):
            flat = linear_projection(
                builder,
                value,
                weight,
                encodings[role],
                node_id=node_id(f"{role}_flat"),
                output_type=tensor_type(DType.BFLOAT16, (tokens, heads * config.head_dim)),
            )
            return builder.call(
                "tensors.reshape",
                [flat],
                tensor_type(DType.BFLOAT16, (tokens, heads, config.head_dim)),
                id=node_id(role),
                attrs={"shape": (tokens, heads, config.head_dim)},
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
    query = builder.call(
        "nn.rope", [query, cosine, sine], query.type, id=node_id("query_rope"))
    key = builder.call(
        "nn.rope", [key, cosine, sine], key.type, id=node_id("key_rope"))

    cache_config = paged_attention_state_config_from_type(state.type)
    attention_layout = ("seq", "head", "dim")
    cache_pack_attrs = {
        "lanes": (cache_config.lanes,),
        "axes": (attention_layout.index("dim"),),
    }

    def cache_pack(role: str, tensor):
        packed_type = Pack.infer_type((tensor,), cache_pack_attrs)
        return builder.call(
            "tensors.pack",
            [tensor],
            packed_type,
            id=node_id(f"{role}_cache_pack"),
            attrs=cache_pack_attrs,
        )

    packed_query = cache_pack("query", query)
    packed_key = cache_pack("key", key)
    packed_value = cache_pack("value", value_slots)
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
    unpack_attrs = {"axes": (attention_layout.index("dim"),)}
    attended = builder.call(
        "tensors.unpack",
        [attended],
        Unpack.infer_type((attended,), unpack_attrs),
        id=node_id("paged_attention_unpacked"),
        attrs=unpack_attrs,
    )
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
