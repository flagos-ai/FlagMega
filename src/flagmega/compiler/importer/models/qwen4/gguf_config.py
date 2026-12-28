# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Translate GGUF configuration into typed decoder dimensions."""

from __future__ import annotations

from dataclasses import dataclass

from flagmega.compiler.importer.core.checkpoint import GGUFCheckpoint, _gguf_positive_int
from flagmega.compiler.importer.models.qwen4.config import Qwen4Config
from flagmega.errors import ImporterError


def qwen4_gguf_config(checkpoint):
    """Native ARM Qwen4 (llama.cpp qwen4exp) config in GGUF terms.

    The shared GGUFCheckpoint dispatch synthesizes the upstream ``qwen4_moe``
    descriptor for this architecture; the native decode importer instead needs
    the ``qwen4`` text_config schema plus the
    gguf quantization_config descriptor, so rebuild it from the raw metadata.
    """
    arch = str(checkpoint._metadata("general.architecture", ""))

    def meta(name, default=None):
        return checkpoint._metadata(f"{arch}.{name}", default)

    def positive(name, default=None):
        return _gguf_positive_int(meta(name, default), name)

    def int_list(name):
        value = meta(name)
        if not isinstance(value, (list, tuple)) or any(type(x) is not int or x < 0 for x in value):
            raise ImporterError(f"GGUF metadata {arch}.{name} must be a list of nonnegative integers.")
        return tuple(value)

    blocks = positive("block_count")
    mtp = int(meta("nextn_predict_layers", 0))
    layers = blocks - mtp
    if layers <= 0:
        raise ImporterError("GGUF Qwen4 checkpoint must contain at least one decoder layer beyond MTP.")
    recurrent = meta("attention.recurrent_layers")
    if not isinstance(recurrent, (list, tuple)) or len(recurrent) != blocks:
        raise ImporterError("GGUF Qwen4 attention.recurrent_layers must describe every block.")
    compress = int_list("attention.compress_ratios")
    if len(compress) != blocks:
        raise ImporterError("GGUF Qwen4 attention.compress_ratios must describe every block.")
    embedding = checkpoint._raw.get("token_embd.weight")
    if embedding is None or len(embedding.shape) != 2:
        raise ImporterError("GGUF Qwen4 checkpoint requires a token_embd.weight matrix.")
    vocab = checkpoint._metadata("tokenizer.ggml.tokens")
    table = checkpoint._raw.get("per_layer_token_embd.weight")
    sections = int_list("rope.dimension_sections")
    text = {
        "num_hidden_layers": layers,
        "num_mtp_layers": mtp,
        "layer_types": ["linear_attention" if recurrent[i] else "full_attention" for i in range(layers)],
        "compress_ratios": list(compress[:layers]),
        "vocab_size": len(vocab) if isinstance(vocab, list) else int(embedding.shape[1]),
        "hidden_size": positive("embedding_length"),
        "num_attention_heads": positive("attention.head_count"),
        "num_key_value_heads": positive("attention.head_count_kv"),
        "head_dim": positive("attention.key_length"),
        "value_head_dim": positive("attention.value_length"),
        "rotary_dim": positive("rope.dimension_count"),
        "rope_sections": list(sections),
        "rope_theta": float(meta("rope.freq_base", 10000000.0)),
        "rms_norm_eps": float(meta("attention.layer_norm_rms_epsilon", 1e-6)),
        "num_experts": positive("expert_count"),
        "num_experts_per_tok": positive("expert_used_count"),
        "moe_intermediate_size": positive("expert_feed_forward_length"),
        "shared_expert_intermediate_size": positive("expert_shared_feed_forward_length"),
        "linear_conv_kernel_dim": positive("ssm.conv_kernel"),
        "linear_key_head_dim": positive("ssm.state_size"),
        "linear_num_key_heads": positive("ssm.group_count"),
        "linear_num_value_heads": positive("ssm.time_step_rank"),
        "linear_inner_size": positive("ssm.inner_size"),
        "hyper_connections": positive("hyper_connection.count"),
        "hyper_connection_rank": positive("hyper_connection.low_rank"),
        "indexer_heads": positive("attention.indexer.head_count"),
        "indexer_head_dim": positive("attention.indexer.key_length"),
        "indexer_top_k": positive("attention.indexer.top_k"),
        "ple_layers": list(int_list("ple.layers")),
        "ple_ngram_size": positive("ple.ngram_size"),
        "ple_heads_per_ngram": positive("ple.heads_per_ngram"),
        "ple_conv_kernel": positive("ple.conv_kernel"),
        "ple_head_dim": positive("embedding_length_per_layer_input"),
        "ple_layer_multipliers": list(int_list("ple.layer_multipliers")),
        "ple_head_offsets": list(int_list("ple.head_offsets")),
        "ple_head_vocab_sizes": list(int_list("ple.head_vocab_sizes")),
        "ple_eos_token_id": int(meta("ple.eos_token_id")),
        "ple_image_token_id": meta("ple.image_token_id"),
        "ple_table_rows": None if table is None else int(table.shape[1]),
        "tie_word_embeddings": "output.weight" not in checkpoint._raw,
    }
    return {
        "model_type": "qwen4",
        "architectures": ["Qwen4ForConditionalGeneration"],
        "text_config": text,
        "quantization_config": {
            "quant_method": "gguf",
            "activation_scheme": "native",
            "fmt": "/".join(sorted({str(t.tensor_type.name) for t in checkpoint._raw.values()
                                    if str(t.tensor_type.name) in GGUFCheckpoint._QUANTIZED})),
        },
        "gguf": {"path": checkpoint.path.name, "architecture": arch, "value_head_order": "tiled"},
    }


@dataclass(frozen=True)
class Qwen4GgufConfig(Qwen4Config):

    @classmethod
    def parse(cls, source):
        # Native packed GGUF storage is the contract; strip the synthesized
        # quantization_config descriptor rather than rejecting it.
        stripped = {key: value for key, value in source.items() if key != "quantization_config"}
        return super().parse(stripped)
