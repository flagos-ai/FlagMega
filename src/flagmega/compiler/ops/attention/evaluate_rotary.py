# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for attention operators."""

from __future__ import annotations

from math import prod

from flagmega.abi.states.paged_attention import PagedAttentionState, _scalar_bool, _scalar_int
from flagmega.compiler.core.evaluator.providers.registry import register_evaluator
from flagmega.errors import EvaluationError
from flagmega.ir.ops.compute_profile import require_host_reference
from flagmega.ir.ops.nn.attention.attention_layout import to_seq_head_dim
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.vector_storage import unpack_physical


@register_evaluator("nn.rotary_cache_table")
def evaluate_rotary_cache_table(cls, node, arguments, context):
    from flagmega.compiler.core.evaluator.math_ref.fp_emulation.rotary_cache import rotary_table
    return rotary_table(node.attrs["positions"], node.attrs["inverse_frequencies"],
                        node.attrs["attention_scaling"], node.attrs["output_dtype"])


@register_evaluator("nn.rotary_embedding")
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
    cosine = (frequency.cos() * scale).to(dtype).reshape(shape)
    sine = (frequency.sin() * scale).to(dtype).reshape(shape)
    if node.attrs.get("packed"):
        return context.torch.cat((cosine, sine), dim=1)
    return cosine, sine


@register_evaluator("nn.update_paged_attention_kv_cache")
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
    if node.attrs["cache_kind"] == "index":
        from flagmega.abi.states.dsa_indexer import DsaIndexerState

        if not isinstance(state, DsaIndexerState):
            raise EvaluationError("Sparse index update requires its index cache.")
        state.append(slots.squeeze(1), layer_id=_scalar_int(cls.layer_id.read(arguments)),
                     advance_sequence=_scalar_bool(cls.advance_sequence.read(arguments)))
        return state
    if not isinstance(state, PagedAttentionState):
        raise EvaluationError("UpdatePagedAttentionKVCache requires a paged state.")
    state.update(
        slots,
        cache_kind=str(node.attrs["cache_kind"]),
        layer_id=_scalar_int(cls.layer_id.read(arguments)),
        advance_sequence=_scalar_bool(cls.advance_sequence.read(arguments)),
    )
    return state
