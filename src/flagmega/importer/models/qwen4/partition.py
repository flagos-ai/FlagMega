# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B (`qwen4exp`) text decoder importer with HC, PLE, GDN, QSA-full and MoE."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from flagmega.errors import ImporterError
from flagmega.importer.core.source import attach_import_source_locations
from flagmega.importer.ggml_decoder import NATIVE_ENCODINGS
from flagmega.importer.gguf_in_place import InPlaceGGUFCheckpoint
from flagmega.importer.models.qwen4.partition_config import Qwen4ExpConfig as Qwen4ExpConfig
from flagmega.importer.models.qwen4.partition_graph import _Qwen4ExpGraph
from flagmega.importer.numerics.dense_decode import DenseDecodeNumerics, dense_decode_numerics
from flagmega.ir import verify_module
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig


class Qwen4ExpImporter:
    """Import Qwen4-35B-A3B (`qwen4exp`) GGUF checkpoints as decode or prefill programs of a layer range."""

    def __init__(
        self,
        checkpoint,
        *,
        revision: str = "qwen4exp-gguf",
        block_size: int = 16,
        num_blocks: int = 128,
        layers=None,
        part: str | None = None,
        numerics: str | DenseDecodeNumerics = "flagmega-bf16",
        num_tokens: int = 1,
        execution_phase: str | None = None,
        last_logits: bool = False,
        host_embedding: bool = False,
    ) -> None:
        self.checkpoint = InPlaceGGUFCheckpoint(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        self.revision = revision
        self.config = c = Qwen4ExpConfig.parse(self.checkpoint.config)
        self.numerics = numerics if isinstance(numerics, DenseDecodeNumerics) else dense_decode_numerics(numerics)
        if type(num_tokens) is not int or num_tokens <= 0:
            raise ImporterError("Qwen4Exp num_tokens must be a positive integer.")
        if type(block_size) is not int or block_size <= 0 or type(num_blocks) is not int or num_blocks <= 0:
            raise ImporterError("Qwen4Exp block_size and num_blocks must be positive integers.")
        context_capacity = block_size * num_blocks
        if context_capacity > c.indexer_budget:
            raise ImporterError(
                f"Qwen4Exp dense paged attention only matches QSA within the indexer_budget ({c.indexer_budget} "
                f"tokens); requested context capacity {context_capacity} (block_size={block_size}, "
                f"num_blocks={num_blocks})."
            )
        if num_tokens > context_capacity:
            raise ImporterError(
                f"Qwen4Exp num_tokens ({num_tokens}) exceeds context capacity ({context_capacity})."
            )
        self.num_tokens = num_tokens
        self.execution_phase = execution_phase or ("decode" if num_tokens == 1 else "prefill")
        if self.execution_phase not in ("decode", "prefill"):
            raise ImporterError("Qwen4Exp execution_phase must be decode or prefill.")
        if part not in (None, "prefix", "middle", "suffix"):
            raise ImporterError("Qwen4Exp part must be None, 'prefix', 'middle' or 'suffix'.")
        self.part = part
        self.last_logits = bool(last_logits)
        self.host_embedding = bool(host_embedding)
        self.layers = tuple(range(c.num_hidden_layers)) if layers is None else tuple(layers)
        if (not self.layers and part not in ("prefix", "suffix")) or len(set(self.layers)) != len(self.layers) or any(
            type(i) is not int or not 0 <= i < c.num_hidden_layers for i in self.layers
        ):
            raise ImporterError("Qwen4Exp requested layer indices are invalid.")
        self.model_prefix = "model."
        counts = Counter(c.layer_types[i] for i in self.layers)
        self.gdn_config = GatedDeltaNetStateConfig(
            max(1, counts["linear_attention"]),
            c.num_key_heads,
            c.num_value_heads,
            c.key_head_dim,
            c.value_head_dim,
            c.conv_kernel_size,
            c.hidden_size,
            activation_dtype=self.numerics.convolution_state,
        )
        self.paged_config = PagedAttentionStateConfig(
            max(1, counts["full_attention"]),
            c.num_key_value_heads,
            c.head_dim,
            block_size=block_size,
            num_blocks=num_blocks,
            cache_dtype=self.numerics.kv_cache,
        )
        self.imported_ple_layers = tuple(i for i in self.layers if i in c.ple_layers)
        # Reuses GatedDeltaNetState for the stateful dilated PLE conv1d (conv_dim=hc_width, kernel=10):
        # 2*1*4 + 1*(hc_width - 8) = hc_width, tiny 128 KB unused recurrent + 288 KB conv state.
        self.ple_conv_config = (
            GatedDeltaNetStateConfig(
                len(self.imported_ple_layers),
                1,
                1,
                4,
                c.hc_width - 8,
                c.ple_expanded_kernel,
                c.hidden_size,
                activation_dtype=self.numerics.convolution_state,
            )
            if self.imported_ple_layers
            else None
        )

    def info(self, key: str, shape: tuple[int, ...]):
        info = self.checkpoint.tensor_info(key)
        if info.shape != shape:
            raise ImporterError(f"Tensor {key!r} requires shape {shape}, got {info.shape}.")
        if info.quant_type not in NATIVE_ENCODINGS:
            raise ImporterError(f"Unsupported GGUF encoding {info.quant_type!r} for {key!r}.")
        return info

    def import_module(self):
        c = self.config
        tokens = self.num_tokens
        ple_meta = None
        raw_ple = self.checkpoint.config.get("text_config", {}).get("ple")
        if self.imported_ple_layers and isinstance(raw_ple, dict):
            ple_meta = dict(raw_ple)
            ple_meta["gguf_path"] = str(self.checkpoint.tensor_path(ple_meta["tensor_name"]))
        metadata = {
            "architecture": "Qwen4MoeForCausalLM",
            "model_type": "qwen4_moe",
            "mode": "decode-1" if self.execution_phase == "decode" else "prefill",
            "execution_phase": self.execution_phase,
            "tokens_per_call": tokens,
            "scope": "text-decoder",
            "revision": self.revision,
            "model_prefix": self.model_prefix,
            "num_hidden_layers": len(self.layers),
            "source_num_hidden_layers": c.num_hidden_layers,
            "imported_layer_indices": self.layers,
            "layer_types": tuple(c.layer_types[i] for i in self.layers),
            "hidden_size": c.hidden_size,
            "hc_count": c.hc_count,
            "hc_width": c.hc_width,
            "vocab_size": c.vocab_size,
            "numerical_contract": "nncase",
        }
        if ple_meta is not None:
            metadata["ple"] = ple_meta
        if self.host_embedding and self.part in (None, "prefix"):
            span = self.checkpoint.tensor_byte_range(self.model_prefix + "embed_tokens.weight")
            metadata["host_embedding"] = {
                "gguf_path": str(span.path),
                "quant_type": span.quant_type or "F32",
                "data_offset": int(span.offset),
                "vocab_size": c.vocab_size,
                "hidden_size": c.hidden_size,
            }
        if self.numerics.name != "flagmega-bf16":
            metadata["numerics_profile"] = self.numerics.name
        if self.part is not None:
            metadata["model_part"] = self.part
        graph = _Qwen4ExpGraph(self, dialect="high_level", stage="imported", entry="main", metadata=metadata).build()
        return verify_module(
            attach_import_source_locations(graph, architecture=metadata["architecture"], revision=self.revision)
        )


__all__ = ["Qwen4ExpConfig", "Qwen4ExpImporter"]
