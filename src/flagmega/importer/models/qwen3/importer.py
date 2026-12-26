# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen3 dense decoder-layer importer aligned with nncase's Qwen3 path."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from flagmega.errors import ImporterError
from flagmega.importer.blocks.attention import build_paged_attention as _build_attention_dataflow
from flagmega.importer.core.checkpoint import (
    Checkpoint,
    DirectoryCheckpoint,
    TensorInfo,
)
from flagmega.importer.core.ragged import DEFAULT_RAGGED_BATCH, RaggedBatch
from flagmega.importer.core.source import attach_import_source_locations
from flagmega.importer.models.qwen3.config import Qwen3LayerConfig as Qwen3LayerConfig
from flagmega.importer.models.qwen3.config import _optional_int as _optional_int
from flagmega.importer.models.qwen3.config import _positive_int as _positive_int
from flagmega.importer.models.qwen3.decoder import build_decode_body as build_decode_body
from flagmega.importer.models.qwen3.model import Qwen3ModelImporter as Qwen3ModelImporter
from flagmega.ir import (
    DType,
    IRBuilder,
    IRModule,
    get_definition,
    tensor_type,
    verify_module,
)
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig

NATIVE_ENCODINGS = ("IQ4_XS", "Q4_K", "Q4_0", "Q4_1", "Q6_K")


def _native_attrs(encoding):
    return {} if encoding is None else {"weight_encoding": encoding}


def _reject_native_profile(profile):
    if profile is not None:
        raise ImporterError("Qwen3 native_compute_profile is not available on this branch.")
    return None


class Qwen3LayerImporter:
    """Import the first dense Qwen3 decoder layer for one-token decode.

    The entry boundary intentionally matches the nncase no-lm-head regression:
    token embedding, decoder layer, final RMSNorm and FP32 hidden output.
    """

    def __init__(
        self,
        checkpoint: Checkpoint | str,
        *,
        layer: int = 0,
        block_size: int = 256,
        num_blocks: int = 16,
        revision: str | None = None,
        batch: RaggedBatch = DEFAULT_RAGGED_BATCH,
        native_compute_profile: str | None = None,
    ) -> None:
        if layer != 0:
            raise ImporterError("Qwen3 single-layer P0 currently imports exactly layer 0.")
        self.native_compute_profile = _reject_native_profile(native_compute_profile)
        self.batch = batch
        self.checkpoint = DirectoryCheckpoint(checkpoint) if isinstance(checkpoint, str) else checkpoint
        self.layer = layer
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.revision = revision
        self.config = self._parse_config(self.checkpoint.config)
        self.layer_prefix = self._discover_layer_prefix(self.checkpoint.keys, layer)
        self.model_prefix = self.layer_prefix[:-len(f"layers.{layer}.")]
        self.state_config = PagedAttentionStateConfig(
            self.config.num_hidden_layers,
            self.config.num_key_value_heads,
            self.config.head_dim,
            block_size=block_size,
            num_blocks=num_blocks,
            **batch.paged_options,
            cache_dtype=DType.BFLOAT16,
        )

    def import_module(self) -> IRModule:
        config = self.config
        builder = IRBuilder(
            dialect="high_level",
            stage="imported",
            metadata={
                "architecture": "Qwen3ForCausalLM",
                "model_type": "qwen3",
                "layer": self.layer,
                "num_layers": 1,
                "shape_bucket": self.batch.declaration(logits=False),
                "output_boundary": "final_norm_hidden_fp32",
                "revision": self.revision,
                "layer_prefix": self.layer_prefix,
                "model_prefix": self.model_prefix,
                "vocab_size": config.vocab_size,
                "padding_idx": config.padding_idx,
                "num_hidden_layers": config.num_hidden_layers,
                "hidden_size": config.hidden_size,
                "intermediate_size": config.intermediate_size,
                "num_attention_heads": config.num_attention_heads,
                "num_key_value_heads": config.num_key_value_heads,
                "head_dim": config.head_dim,
                "rope_theta": config.rope_theta,
                "max_position_embeddings": config.max_position_embeddings,
                "paged_attention": {
                    "block_size": self.block_size,
                    "num_blocks": self.num_blocks,
                    "cache_layout": [
                        "NumBlocks", "NumLayers", "KV", "BlockSize", "NumKVHeads", "HeadDim",
                    ],
                    "vectorized_axes": ["HeadDim"],
                    "lanes": [8],
                },
            },
        )
        tokens = self.batch.tokens
        hidden_type = tensor_type(DType.BFLOAT16, [tokens, config.hidden_size])
        intermediate_type = tensor_type(DType.BFLOAT16, [tokens, config.intermediate_size])
        output_type = tensor_type(DType.FLOAT32, [tokens, config.hidden_size])
        state_type = self.state_config.ref_type
        input_ids = builder.var("input_ids", tensor_type(DType.INT32, [tokens]), id="input_ids")
        positions = builder.var("positions", tensor_type(DType.INT32, [tokens]), id="positions")
        state = builder.var("paged_attention_kv_cache", state_type, id="paged_attention_kv_cache")

        def weight_at(name: str, key: str, shape: tuple[int, ...]):
            info = self._require_tensor(key, shape, DType.BFLOAT16)
            return builder.weight(
                name, tensor_type(info.dtype, info.shape), source=info.source, key=key,
                id="w_" + name.replace(".", "_"))

        def weight(name: str, shape: tuple[int, ...]):
            return weight_at(name, self.layer_prefix + name, shape)

        embedding_weight = weight_at(
            "embed_tokens.weight",
            self.model_prefix + "embed_tokens.weight",
            (config.vocab_size, config.hidden_size),
        )
        hidden = builder.call(
            "nn.embedding", [input_ids, embedding_weight], hidden_type,
            id="token_embedding", attrs={"padding_idx": config.padding_idx})
        input_norm_weight = weight("input_layernorm.weight", (config.hidden_size, ))
        normalized = builder.call(
            "nn.rms_norm", [hidden, input_norm_weight], hidden_type,
            id="input_norm", attrs={"epsilon": config.epsilon, "weight_bias": 0.0})

        q_weight = weight("self_attn.q_proj.weight", (config.query_size, config.hidden_size))
        k_weight = weight("self_attn.k_proj.weight", (config.kv_size, config.hidden_size))
        v_weight = weight("self_attn.v_proj.weight", (config.kv_size, config.hidden_size))
        q_norm_weight = weight("self_attn.q_norm.weight", (config.head_dim, ))
        k_norm_weight = weight("self_attn.k_norm.weight", (config.head_dim, ))
        o_weight = weight("self_attn.o_proj.weight", (config.hidden_size, config.query_size))
        layer_id = builder.call(
            "builtin.scalar_const", [], tensor_type(DType.INT32, []),
            id="layer_id", attrs={"value": self.layer})
        attention_output, updated_state = _build_attention_dataflow(
            builder,
            prefix="self_attention",
            value=normalized,
            state=state,
            q_weight=q_weight,
            k_weight=k_weight,
            v_weight=v_weight,
            q_norm_weight=q_norm_weight,
            k_norm_weight=k_norm_weight,
            output_weight=o_weight,
            layer_id=layer_id,
            positions=positions,
            config=config,
            output_id="attention_output",
            updated_state_id="updated_state",
        )
        after_attention = builder.call(
            "math.add", [hidden, attention_output], hidden_type, id="after_attention")

        post_norm_weight = weight("post_attention_layernorm.weight", (config.hidden_size, ))
        mlp_input = builder.call(
            "nn.rms_norm", [after_attention, post_norm_weight], hidden_type,
            id="post_attention_norm", attrs={"epsilon": config.epsilon, "weight_bias": 0.0})
        gate_weight = weight("mlp.gate_proj.weight", (config.intermediate_size, config.hidden_size))
        up_weight = weight("mlp.up_proj.weight", (config.intermediate_size, config.hidden_size))
        mlp_gate_up = builder.call(
            "nn.dense_matmul_glu", [mlp_input, gate_weight, up_weight], intermediate_type,
            id="mlp_gate_up", attrs=get_definition("nn.dense_matmul_glu").normalize_attrs({"activation": "silu"}))
        down_weight = weight("mlp.down_proj.weight", (config.hidden_size, config.intermediate_size))
        mlp_output = builder.call(
            "math.matmul", [mlp_gate_up, down_weight], hidden_type,
            id="mlp_down", attrs={"transpose_a": False, "transpose_b": True})
        decoder_output = builder.call(
            "math.add", [after_attention, mlp_output], hidden_type, id="decoder_output")

        final_norm_weight = weight_at(
            "norm.weight", self.model_prefix + "norm.weight", (config.hidden_size, ))
        final_hidden = builder.call(
            "nn.rms_norm", [decoder_output, final_norm_weight], hidden_type,
            id="final_norm", attrs={"epsilon": config.epsilon, "weight_bias": 0.0})
        output = builder.call(
            "tensors.cast", [final_hidden], output_type, id="output",
            attrs={"dtype": DType.FLOAT32.value})
        builder.function("main", [input_ids, positions, state], [output, updated_state])
        return verify_module(attach_import_source_locations(
            builder.build(entry="main"),
            architecture="Qwen3ForCausalLM",
            revision=self.revision,
        ))

    def _require_tensor(self, key: str, shape: tuple[int, ...], dtype: DType) -> TensorInfo:
        info = self.checkpoint.tensor_info(key)
        if info.shape != shape:
            raise ImporterError(f"Tensor {key!r} must have shape {shape}, got {info.shape}.")
        if info.dtype != dtype:
            raise ImporterError(f"Tensor {key!r} must use {dtype.value}, got {info.dtype.value}.")
        return info

    @staticmethod
    def _discover_layer_prefix(keys: tuple[str, ...], layer: int) -> str:
        suffix = f"layers.{layer}.input_layernorm.weight"
        matches = [key[:-len("input_layernorm.weight")] for key in keys if key.endswith(suffix)]
        if len(matches) != 1:
            raise ImporterError(f"Expected one Qwen3 layer-{layer} namespace, got {matches}.")
        return matches[0]

    @staticmethod
    def _parse_config(config: Mapping[str, Any]) -> Qwen3LayerConfig:
        architectures = tuple(str(value) for value in config.get("architectures", ()))
        if config.get("model_type") != "qwen3" or "Qwen3ForCausalLM" not in architectures:
            raise ImporterError("Expected a Qwen3ForCausalLM checkpoint.")
        if bool(config.get("attention_bias", False)) or bool(config.get("mlp_bias", False)):
            raise ImporterError("Qwen3 single-layer P0 requires bias-free attention and MLP projections.")
        if str(config.get("hidden_act", "silu")) not in {"silu", "swish"}:
            raise ImporterError("Qwen3 single-layer P0 requires the SiLU activation.")
        result = Qwen3LayerConfig(
            vocab_size=_positive_int(config, "vocab_size"),
            num_hidden_layers=_positive_int(config, "num_hidden_layers"),
            hidden_size=_positive_int(config, "hidden_size"),
            intermediate_size=_positive_int(config, "intermediate_size"),
            num_attention_heads=_positive_int(config, "num_attention_heads"),
            num_key_value_heads=_positive_int(config, "num_key_value_heads"),
            head_dim=_positive_int(config, "head_dim"),
            epsilon=float(config.get("rms_norm_eps", 1e-6)),
            rope_theta=float(config.get("rope_theta", 1_000_000.0)),
            max_position_embeddings=_positive_int(config, "max_position_embeddings"),
            padding_idx=_optional_int(config.get("pad_token_id")),
            tie_word_embeddings=bool(config.get("tie_word_embeddings", False)),
        )
        if result.num_attention_heads % result.num_key_value_heads:
            raise ImporterError("Qwen3 attention heads must be divisible by KV heads.")
        if result.epsilon <= 0 or result.rope_theta <= 0:
            raise ImporterError("Qwen3 RMS epsilon and RoPE theta must be positive.")
        return result


def import_qwen3_layer(
    checkpoint: Checkpoint | str,
    *,
    layer: int = 0,
    block_size: int = 256,
    num_blocks: int = 16,
    revision: str | None = None,
    native_compute_profile: str | None = None,
) -> IRModule:
    return Qwen3LayerImporter(
        checkpoint, layer=layer, block_size=block_size, num_blocks=num_blocks, revision=revision,
        native_compute_profile=native_compute_profile).import_module()


def import_qwen3_model(
    checkpoint: Checkpoint | str,
    *,
    block_size: int = 256,
    num_blocks: int = 16,
    revision: str | None = None,
    batch: RaggedBatch = DEFAULT_RAGGED_BATCH,
    native_compute_profile: str | None = None,
    execution_phase: str = "ragged",
    num_tokens: int = 1,
) -> IRModule:
    return Qwen3ModelImporter(
        checkpoint,
        block_size=block_size,
        num_blocks=num_blocks,
        revision=revision,
        batch=batch,
        native_compute_profile=native_compute_profile,
        execution_phase=execution_phase,
        num_tokens=num_tokens,
    ).import_module()


__all__ = [
    "Qwen3LayerConfig",
    "Qwen3LayerImporter",
    "Qwen3ModelImporter",
    "import_qwen3_layer",
    "import_qwen3_model",
]
