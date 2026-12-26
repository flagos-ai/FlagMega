# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Llama 3.x dense decoder importer.

Llama-3.2-1B is the first target: bias-free GQA attention without QK-norm,
SiLU/SwiGLU MLP, tied LM head and Llama 3 scaled RoPE (``rope_type:
llama3``).  The scaled-RoPE contract is carried as the exact FP32 inverse
frequency table so the semantic ``nn.rotary_embedding`` op does not have to
re-derive a relaxed frequency schedule from ``theta`` alone.
"""

from __future__ import annotations

from flagmega.errors import ImporterError
from flagmega.importer.blocks.attention import (
    build_paged_attention,
)
from flagmega.importer.core.checkpoint import Checkpoint, DirectoryCheckpoint
from flagmega.importer.core.ragged import DEFAULT_RAGGED_BATCH, RaggedBatch
from flagmega.importer.core.source import attach_import_source_locations
from flagmega.importer.models.llama3.config import Llama3LayerConfig as Llama3LayerConfig
from flagmega.importer.models.llama3.config import _discover_layer_prefix, _parse_config, _require_tensor
from flagmega.importer.models.llama3.config import llama3_inverse_frequencies as llama3_inverse_frequencies
from flagmega.importer.models.llama3.model import Llama3ModelImporter as Llama3ModelImporter
from flagmega.ir import (
    DType,
    IRBuilder,
    IRModule,
    get_definition,
    tensor_type,
    verify_module,
)
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig


class Llama3LayerImporter:
    """Import the first dense Llama decoder layer for one-token decode.

    The entry boundary intentionally matches the reference no-lm-head regression:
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
    ) -> None:
        if layer != 0:
            raise ImporterError("Llama single-layer import currently imports exactly layer 0.")
        self.batch = batch
        self.checkpoint = DirectoryCheckpoint(checkpoint) if isinstance(checkpoint, str) else checkpoint
        self.layer = layer
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.revision = revision
        self.config = _parse_config(self.checkpoint.config)
        self.inverse_frequencies = llama3_inverse_frequencies(self.config)
        self.layer_prefix = _discover_layer_prefix(self.checkpoint.keys, layer)
        self.model_prefix = self.layer_prefix[:-len(f"layers.{layer}.")]
        self.state_config = PagedAttentionStateConfig(
            self.config.num_hidden_layers,
            self.config.num_key_value_heads,
            self.config.head_dim,
            block_size=block_size,
            num_blocks=num_blocks,
            **batch.paged_options,
        )

    def import_module(self) -> IRModule:
        config = self.config
        builder = IRBuilder(
            dialect="high_level",
            stage="imported",
            metadata={
                "architecture": "LlamaForCausalLM",
                "model_type": "llama",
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
                "rope_scaling": dict(config.rope_scaling or {}),
                "max_position_embeddings": config.max_position_embeddings,
                "paged_attention": {
                    "block_size": self.block_size,
                    "num_blocks": self.num_blocks,
                    "cache_layout": [
                        "NumBlocks",
                        "NumLayers",
                        "KV",
                        "BlockSize",
                        "NumKVHeads",
                        "HeadDim",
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
            info = _require_tensor(self.checkpoint, key, shape, DType.BFLOAT16)
            return builder.weight(name, tensor_type(info.dtype, info.shape), source=info.source, key=key,
                                  id="w_" + name.replace(".", "_"))

        def weight(name: str, shape: tuple[int, ...]):
            return weight_at(name, self.layer_prefix + name, shape)

        embedding_weight = weight_at(
            "embed_tokens.weight",
            self.model_prefix + "embed_tokens.weight",
            (config.vocab_size, config.hidden_size),
        )
        hidden = builder.call("nn.embedding", [input_ids, embedding_weight], hidden_type, id="token_embedding",
                              attrs={"padding_idx": config.padding_idx})
        input_norm_weight = weight("input_layernorm.weight", (config.hidden_size, ))
        normalized = builder.call("nn.rms_norm", [hidden, input_norm_weight], hidden_type, id="input_norm",
                                  attrs={"epsilon": config.epsilon, "weight_bias": 0.0})

        q_weight = weight("self_attn.q_proj.weight", (config.query_size, config.hidden_size))
        k_weight = weight("self_attn.k_proj.weight", (config.kv_size, config.hidden_size))
        v_weight = weight("self_attn.v_proj.weight", (config.kv_size, config.hidden_size))
        o_weight = weight("self_attn.o_proj.weight", (config.hidden_size, config.query_size))
        layer_id = builder.call("builtin.scalar_const", [], tensor_type(DType.INT32, []), id="layer_id",
                                attrs={"value": self.layer})
        attention_output, updated_state = build_paged_attention(
            builder,
            prefix="self_attention",
            value=normalized,
            state=state,
            q_weight=q_weight,
            k_weight=k_weight,
            v_weight=v_weight,
            q_norm_weight=None,
            k_norm_weight=None,
            output_weight=o_weight,
            layer_id=layer_id,
            positions=positions,
            config=config,
            output_id="attention_output",
            updated_state_id="updated_state",
            inverse_frequencies=self.inverse_frequencies,
        )
        after_attention = builder.call("math.add", [hidden, attention_output], hidden_type, id="after_attention")

        post_norm_weight = weight("post_attention_layernorm.weight", (config.hidden_size, ))
        mlp_input = builder.call("nn.rms_norm", [after_attention, post_norm_weight], hidden_type,
                                 id="post_attention_norm", attrs={"epsilon": config.epsilon, "weight_bias": 0.0})
        gate_weight = weight("mlp.gate_proj.weight", (config.intermediate_size, config.hidden_size))
        up_weight = weight("mlp.up_proj.weight", (config.intermediate_size, config.hidden_size))
        mlp_gate_up = builder.call("nn.dense_matmul_glu", [mlp_input, gate_weight, up_weight], intermediate_type,
                                   id="mlp_gate_up",
                                   attrs=get_definition("nn.dense_matmul_glu").normalize_attrs({"activation": "silu"}))
        down_weight = weight("mlp.down_proj.weight", (config.hidden_size, config.intermediate_size))
        mlp_output = builder.call("math.matmul", [mlp_gate_up, down_weight], hidden_type, id="mlp_down",
                                  attrs={"transpose_a": False, "transpose_b": True})
        decoder_output = builder.call("math.add", [after_attention, mlp_output], hidden_type, id="decoder_output")

        final_norm_weight = weight_at("norm.weight", self.model_prefix + "norm.weight", (config.hidden_size, ))
        final_hidden = builder.call("nn.rms_norm", [decoder_output, final_norm_weight], hidden_type, id="final_norm",
                                    attrs={"epsilon": config.epsilon, "weight_bias": 0.0})
        output = builder.call("tensors.cast", [final_hidden], output_type, id="output",
                              attrs={"dtype": DType.FLOAT32.value})
        builder.function("main", [input_ids, positions, state], [output, updated_state])
        return verify_module(
            attach_import_source_locations(
                builder.build(entry="main"),
                architecture="LlamaForCausalLM",
                revision=self.revision,
            ))


def import_llama3_layer(
    checkpoint: Checkpoint | str,
    *,
    layer: int = 0,
    block_size: int = 256,
    num_blocks: int = 16,
    revision: str | None = None,
) -> IRModule:
    return Llama3LayerImporter(checkpoint, layer=layer, block_size=block_size, num_blocks=num_blocks,
                               revision=revision).import_module()


def import_llama3_model(
    checkpoint: Checkpoint | str,
    *,
    block_size: int = 256,
    num_blocks: int = 16,
    revision: str | None = None,
    batch: RaggedBatch = DEFAULT_RAGGED_BATCH,
) -> IRModule:
    return Llama3ModelImporter(
        checkpoint,
        block_size=block_size,
        num_blocks=num_blocks,
        revision=revision,
        batch=batch,
    ).import_module()


__all__ = [
    "Llama3LayerConfig",
    "Llama3LayerImporter",
    "Llama3ModelImporter",
    "import_llama3_layer",
    "import_llama3_model",
    "llama3_inverse_frequencies",
]
