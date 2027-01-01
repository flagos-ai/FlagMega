# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build MiniCPM-o's text, KV, and embedding-only host-staging contracts."""

import os
from collections import Counter

from flagmega.compiler.core.importer.core.source import attach_import_source_locations
from flagmega.compiler.models.minicpm_o.config import HEAD_KEY, MODEL_PREFIX, TAP_LAYERS, MiniCpmOConfig
from flagmega.compiler.models.minicpm_o.graph import MiniCpmOGraph
from flagmega.compiler.models.minicpm_o.quant import ATTENTION_PROJECTIONS
from flagmega.errors import ImporterError
from flagmega.io.modelopt_ranges import tensor_range
from flagmega.ir import DimVar, verify_module
from flagmega.ir.schemas.shape_bucket import DECLARATION_SCHEMA_V2, SPECULATIVE_VERIFY_ROLE
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.ir.schemas.states.speculative_verify import (
    GDN_TRACE_LAYOUT,
    MAX_SMALL_T,
    verify_trace_layout,
    with_verify_trace,
)

PAGE_TOKENS = 256
PREFILL_SHORT_MAX = 2048
PREFILL_MAX = 16384


def _buckets():
    return {
        "schema": DECLARATION_SCHEMA_V2,
        "enable": True,
        "variables": {"tokens": {"min": 1, "max": PREFILL_MAX}},
        "buckets": [
            {"id": "small_t", "ranges": {"tokens": [1, MAX_SMALL_T]}, "execution_mode": "cuda_graph",
             "role": SPECULATIVE_VERIFY_ROLE},
            {"id": "prefill_short", "ranges": {"tokens": [MAX_SMALL_T + 1, PREFILL_SHORT_MAX]},
             "execution_mode": "eager_dynamic"},
            {"id": "prefill", "ranges": {"tokens": [PREFILL_SHORT_MAX + 1, PREFILL_MAX]},
             "execution_mode": "eager_dynamic"},
        ],
    }


def _parse_shared_only_moe_layers(raw: str, num_layers: int) -> frozenset[int]:
    if not raw.strip():
        return frozenset()

    skipped = set()
    for entry in raw.split(","):
        try:
            index = int(entry)
        except ValueError as exc:
            raise ImporterError(f"Shared-only MoE layer index must be an integer, got {entry!r}.") from exc
        if not 0 <= index < num_layers:
            raise ImporterError(f"Shared-only MoE layer index {index} is out of range.")
        if index in skipped:
            raise ImporterError(f"Duplicate shared-only MoE layer index {index}.")
        skipped.add(index)

    if len(skipped) >= num_layers:
        raise ImporterError("Shared-only MoE cannot bypass all layers.")
    if skipped.intersection(TAP_LAYERS):
        raise ImporterError("DSpark tap layers must retain full MoE.")
    return frozenset(skipped)


def import_text(checkpoint, revision, *, layer=None):
    config = MiniCpmOConfig.parse(checkpoint.config)
    if layer is not None and (type(layer) is not int or not 0 <= layer < config.num_hidden_layers):
        raise ImporterError("MiniCPMO requested layer is out of range.")
    layers = tuple(range(config.num_hidden_layers)) if layer is None else (layer,)
    shared_only_layers = _parse_shared_only_moe_layers(
        os.environ.get("FLAGMEGA_MINICPM_SHARED_ONLY_MOE_LAYERS", ""), config.num_hidden_layers,
    )
    counts = Counter(config.layer_types[index] for index in layers)
    taps = tuple(index for index in TAP_LAYERS if index in layers)
    gdn = GatedDeltaNetStateConfig(
        max(1, counts["linear_attention"]), config.num_key_heads, config.num_value_heads, config.key_head_dim,
        config.value_head_dim, config.conv_kernel_size, config.hidden_size,
    ).ref_type
    if taps == TAP_LAYERS:
        gdn = with_verify_trace(gdn, verify_trace_layout(GDN_TRACE_LAYOUT, MAX_SMALL_T))
    num_pages = (config.max_position_embeddings + MAX_SMALL_T + PAGE_TOKENS - 1) // PAGE_TOKENS
    default_kv_quant = "fp8_e4m3" if config.head_dim == 256 else None
    kv_quant = os.environ.get("FLAGMEGA_MINICPM_KV_QUANT", default_kv_quant)
    if kv_quant is not None and kv_quant not in {"int8_g64", "fp8_e4m3", "nvfp4_g16"}:
        raise ImporterError("FLAGMEGA_MINICPM_KV_QUANT must be int8_g64, fp8_e4m3, or nvfp4_g16.")
    if kv_quant == "fp8_e4m3" and config.head_dim != 256:
        kv_quant = None
    paged = PagedAttentionStateConfig(
        max(1, counts["full_attention"]), config.num_key_value_heads, config.head_dim,
        block_size=PAGE_TOKENS, num_blocks=num_pages,
        cache_dtype="uint8" if kv_quant else "bfloat16", kv_quant=kv_quant,
    )
    key = MODEL_PREFIX + "embed_tokens.weight"
    span = tensor_range(checkpoint, key, "bfloat16", (config.vocab_size, config.hidden_size))
    root = getattr(checkpoint, "root", None)
    metadata = {
        "architecture": "MiniCPMO",
        "model_type": "minicpmo",
        "scope": "text-decoder",
        "revision": revision,
        "model_prefix": MODEL_PREFIX,
        "checkpoint_path": str(root) if root is not None else None,
        "imported_layer_indices": layers,
        "layer_types": tuple(config.layer_types[index] for index in layers),
        "num_hidden_layers": len(layers),
        "num_experts": config.num_experts,
        "num_experts_per_tok": config.num_experts_per_tok,
        "hidden_size": config.hidden_size,
        "vocab_size": config.vocab_size,
        "shape_bucket": _buckets(),
        "batched": True,
        "has_qsa_index": False,
        "ple_layer_ids": (),
        "max_sequence_length": paged.max_sequence_length,
        "dflash_tap_layers": taps,
        "dflash_head_key": HEAD_KEY,
        "retain_speculative_taps": True,
        "speculative_state_abi": 1,
        "specialize_buckets_before_fusion": True,
        "sm120_lazy_gdn_commit": True,
        "compact_shared_expert_overlap": True,
        "int8_head_weight_layout": "int8_dp4a_3_3_2",
        "int8_head_bit_planes": "dp4a_3_3_2",
        "dense_projection_encoding": "Q6_K",
        "nvfp4_repacked_projections": tuple(sorted(ATTENTION_PROJECTIONS)),
        "numerical_contract": "minicpm-o-nvfp4-q6k-q8-text",
        "host_token_embedding": {"key": key, "width": config.hidden_size, "padding_idx": config.padding_idx},
        "host_staging_tables": {
            "vocab_size": config.vocab_size,
            "eos_token_id": config.eos_token_id,
            "ngram_size": 0,
            "ngram_heads": 0,
            "heads_per_ngram": 0,
            "sources": [{"path": str(span.path)}],
            "tables": [],
            "token_embedding": {
                "source": 0, "offset": span.offset, "nbytes": span.nbytes,
                "padding_idx": config.padding_idx, "host_shape": [1, config.hidden_size], "rows_parameter_index": 3,
            },
        },
    }
    if shared_only_layers:
        metadata["shared_only_moe_layers"] = tuple(sorted(shared_only_layers))
    graph = MiniCpmOGraph(
        checkpoint, config, layers, counts, DimVar("tokens", 1, PREFILL_MAX), gdn, paged.ref_type,
        metadata=metadata, shared_only_moe_layers=shared_only_layers,
    ).build()
    return verify_module(attach_import_source_locations(graph, architecture="MiniCPMO", revision=revision))
