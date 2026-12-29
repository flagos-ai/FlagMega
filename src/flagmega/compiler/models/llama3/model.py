# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the full decoder model and its output entry."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial

from flagmega.compiler.core.importer.blocks.attention import (
    build_paged_attention,
    build_rotary_embedding,
)
from flagmega.compiler.core.importer.blocks.embedding import language_model_head, logits_rows, token_embedding
from flagmega.compiler.core.importer.blocks.ffn import gated_projection
from flagmega.compiler.core.importer.core.architecture import ArchitectureSpec
from flagmega.compiler.core.importer.core.checkpoint import Checkpoint, DirectoryCheckpoint
from flagmega.compiler.core.importer.core.ragged import DEFAULT_RAGGED_BATCH, RaggedBatch
from flagmega.compiler.core.importer.core.source import attach_import_source_locations
from flagmega.compiler.models.llama3.config import (
    _discover_layer_prefix,
    _parse_config,
    _require_tensor,
    llama3_inverse_frequencies,
)
from flagmega.errors import ImporterError
from flagmega.ir import (
    DType,
    IRBuilder,
    IRModule,
    TupleType,
    effect,
    tensor_type,
    verify_module,
)
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig


class Llama3ModelImporter:
    """Import a complete dense Llama causal-LM decode step.

    ``main`` owns embedding, per-layer weights, LM head and sampling while
    every layer calls one reusable semantic ``decode_layer`` function, the
    same boundary contract the Qwen3 importer establishes.
    """

    def __init__(
        self,
        checkpoint: Checkpoint | str,
        *,
        block_size: int = 256,
        num_blocks: int = 16,
        revision: str | None = None,
        batch: RaggedBatch = DEFAULT_RAGGED_BATCH,
    ) -> None:
        self.batch = batch
        self.checkpoint = (DirectoryCheckpoint(checkpoint) if isinstance(checkpoint, str) else checkpoint)
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.revision = revision
        self.config = _parse_config(self.checkpoint.config)
        self.inverse_frequencies = llama3_inverse_frequencies(self.config)
        self.layer_prefixes = tuple(
            _discover_layer_prefix(self.checkpoint.keys, layer) for layer in range(self.config.num_hidden_layers))
        model_prefixes = {prefix[:-len(f"layers.{layer}.")] for layer, prefix in enumerate(self.layer_prefixes)}
        if len(model_prefixes) != 1:
            raise ImporterError(f"Llama decoder layers do not share one model namespace: {sorted(model_prefixes)}.")
        self.model_prefix = next(iter(model_prefixes))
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
                "layer": None,
                "scope": "text-decoder",
                "shape_bucket": self.batch.declaration(),
                "num_layers": config.num_hidden_layers,
                "output_boundary": "logits_fp32_and_greedy_token",
                "revision": self.revision,
                "layer_prefixes": self.layer_prefixes,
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
                "tie_word_embeddings": config.tie_word_embeddings,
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
        rows = self.batch.logits_rows
        head_logits_bf16_type = tensor_type(DType.BFLOAT16, [rows, config.vocab_size])
        head_logits_type = tensor_type(DType.FLOAT32, [rows, config.vocab_size])
        token_type = tensor_type(DType.INT32, [rows])
        logits_indices = builder.var("logits_indices", token_type, id="logits_indices")
        state_type = self.state_config.ref_type
        input_ids = builder.var("input_ids", tensor_type(DType.INT32, [tokens]), id="input_ids")
        positions = builder.var("positions", tensor_type(DType.INT32, [tokens]), id="positions")
        state = builder.var("paged_attention_kv_cache", state_type, id="paged_attention_kv_cache")
        entry_state = state

        def weight_at(
            name: str,
            key: str,
            shape: tuple[int, ...],
            *,
            node_id: str,
            rdata_group: Mapping[str, object] | None = None,
        ):
            info = _require_tensor(self.checkpoint, key, shape, DType.BFLOAT16)
            return builder.weight(
                name,
                tensor_type(info.dtype, info.shape),
                source=info.source,
                key=key,
                id=node_id,
                metadata=({} if rdata_group is None else {"rdata_group": dict(rdata_group)}),
            )

        embedding_weight = weight_at(
            "embed_tokens.weight",
            self.model_prefix + "embed_tokens.weight",
            (config.vocab_size, config.hidden_size),
            node_id="w_embed_tokens_weight",
        )
        hidden = token_embedding(
            builder, input_ids, embedding_weight, hidden_type, padding_idx=config.padding_idx,
        )

        def decode_parameter(name: str, value_type):
            return builder.var(
                name,
                value_type,
                id=f"decode_layer_{name}",
                metadata={"function_parameter": "decode_layer"},
            )

        position_embeddings = build_rotary_embedding(
            builder,
            prefix="main",
            value=hidden,
            positions=positions,
            config=config,
            inverse_frequencies=self.inverse_frequencies,
        )
        decode_cos = decode_parameter("rotary_cos", position_embeddings[0].type)
        decode_sin = decode_parameter("rotary_sin", position_embeddings[1].type)

        decode_hidden = decode_parameter("hidden", hidden_type)
        decode_state = decode_parameter("state", state_type)
        decode_input_norm_weight = decode_parameter("input_norm_weight",
                                                    tensor_type(DType.BFLOAT16, [config.hidden_size]))
        decode_q_weight = decode_parameter("q_weight",
                                           tensor_type(DType.BFLOAT16, [config.query_size, config.hidden_size]))
        decode_k_weight = decode_parameter("k_weight", tensor_type(DType.BFLOAT16,
                                                                   [config.kv_size, config.hidden_size]))
        decode_v_weight = decode_parameter("v_weight", tensor_type(DType.BFLOAT16,
                                                                   [config.kv_size, config.hidden_size]))
        decode_o_weight = decode_parameter("o_weight",
                                           tensor_type(DType.BFLOAT16, [config.hidden_size, config.query_size]))
        decode_post_norm_weight = decode_parameter("post_norm_weight", tensor_type(DType.BFLOAT16,
                                                                                   [config.hidden_size]))
        decode_gate_weight = decode_parameter(
            "gate_weight",
            tensor_type(DType.BFLOAT16, [config.intermediate_size, config.hidden_size]),
        )
        decode_up_weight = decode_parameter(
            "up_weight",
            tensor_type(DType.BFLOAT16, [config.intermediate_size, config.hidden_size]),
        )
        decode_down_weight = decode_parameter(
            "down_weight",
            tensor_type(DType.BFLOAT16, [config.hidden_size, config.intermediate_size]),
        )
        decode_layer_id = decode_parameter("layer_id", tensor_type(DType.INT32, []))
        decode_parameters = (
            decode_hidden,
            decode_state,
            decode_input_norm_weight,
            decode_q_weight,
            decode_k_weight,
            decode_v_weight,
            decode_o_weight,
            decode_post_norm_weight,
            decode_gate_weight,
            decode_up_weight,
            decode_down_weight,
            decode_layer_id,
            decode_cos,
            decode_sin,
        )

        attention = partial(
            build_paged_attention,
            builder,
            prefix="decode_layer",
            q_weight=decode_q_weight,
            k_weight=decode_k_weight,
            v_weight=decode_v_weight,
            q_norm_weight=None,
            k_norm_weight=None,
            output_weight=decode_o_weight,
            layer_id=decode_layer_id,
            config=config,
            output_id="decode_layer_attention_output",
            updated_state_id="decode_layer_updated_state",
            position_embeddings=(decode_cos, decode_sin),
        )

        name = "decode_layer"

        def feed_forward(value):
            projected = gated_projection(
                builder, value, decode_gate_weight, decode_up_weight, intermediate_type, name=f"{name}_mlp_gate_up",
            )
            return builder.call(
                "math.matmul", [projected, decode_down_weight], hidden_type, id=f"{name}_mlp_down",
                attrs={"transpose_a": False, "transpose_b": True},
            )

        architecture = ArchitectureSpec(attention=attention, feed_forward=feed_forward, epsilon=config.epsilon)
        decode_output, decode_updated_state = architecture.build_layer(
            builder, decode_hidden, decode_state, decode_input_norm_weight, decode_post_norm_weight, name=name,
        )

        for layer, layer_prefix in enumerate(self.layer_prefixes):
            prefix = f"layer_{layer}"

            def layer_weight(name: str, shape: tuple[int, ...], layer: int = layer, layer_prefix: str = layer_prefix,
                             prefix: str = prefix):
                return weight_at(
                    f"layers.{layer}.{name}",
                    layer_prefix + name,
                    shape,
                    node_id=f"w_{prefix}_{name.replace('.', '_')}",
                    rdata_group={
                        "name": f"llama3.layer.{name}",
                        "index": layer,
                        "count": config.num_hidden_layers,
                    },
                )

            input_norm_weight = layer_weight("input_layernorm.weight", (config.hidden_size, ))
            q_weight = layer_weight("self_attn.q_proj.weight", (config.query_size, config.hidden_size))
            k_weight = layer_weight("self_attn.k_proj.weight", (config.kv_size, config.hidden_size))
            v_weight = layer_weight("self_attn.v_proj.weight", (config.kv_size, config.hidden_size))
            o_weight = layer_weight("self_attn.o_proj.weight", (config.hidden_size, config.query_size))
            post_norm_weight = layer_weight("post_attention_layernorm.weight", (config.hidden_size, ))
            gate_weight = layer_weight("mlp.gate_proj.weight", (config.intermediate_size, config.hidden_size))
            up_weight = layer_weight("mlp.up_proj.weight", (config.intermediate_size, config.hidden_size))
            down_weight = layer_weight("mlp.down_proj.weight", (config.hidden_size, config.intermediate_size))
            layer_id = builder.call(
                "builtin.scalar_const",
                [],
                tensor_type(DType.INT32, []),
                id=f"{prefix}_id",
                attrs={"value": layer},
            )
            call = builder.call(
                "builtin.call",
                [
                    hidden,
                    state,
                    input_norm_weight,
                    q_weight,
                    k_weight,
                    v_weight,
                    o_weight,
                    post_norm_weight,
                    gate_weight,
                    up_weight,
                    down_weight,
                    layer_id,
                    *position_embeddings,
                ],
                TupleType((hidden_type, state_type)),
                id=f"{prefix}_decode_layer_call",
                effect=effect("read_write", "paged_attention_kv_cache"),
                attrs={"callee": "decode_layer"},
                metadata={"layer_index": layer},
            )
            hidden = builder.call(
                "builtin.get_item",
                [call],
                hidden_type,
                id=f"{prefix}_decoder_output",
                attrs={"index": 0},
            )
            state = builder.call(
                "builtin.get_item",
                [call],
                state_type,
                id=("updated_state" if layer + 1 == config.num_hidden_layers else f"{prefix}_updated_state"),
                attrs={"index": 1},
            )

        final_norm_weight = weight_at(
            "norm.weight",
            self.model_prefix + "norm.weight",
            (config.hidden_size, ),
            node_id="w_norm_weight",
        )
        head_hidden_type = tensor_type(DType.BFLOAT16, [rows, config.hidden_size])
        head_input = logits_rows(builder, hidden, logits_indices, head_hidden_type)
        final_hidden = builder.call(
            "nn.rms_norm",
            [head_input, final_norm_weight],
            head_hidden_type,
            id="final_norm",
            attrs={"epsilon": config.epsilon, "weight_bias": 0.0},
        )
        if config.tie_word_embeddings:
            lm_head_weight = embedding_weight
        else:
            lm_head_weight = weight_at(
                "lm_head.weight",
                "lm_head.weight",
                (config.vocab_size, config.hidden_size),
                node_id="w_lm_head_weight",
            )
        logits = language_model_head(
            builder, final_hidden, lm_head_weight, output_type=head_logits_type,
            dense_output_type=head_logits_bf16_type,
        )
        next_token = builder.call("nn.greedy_sample", [logits], token_type, id="next_token")
        builder.function("main", [input_ids, positions, logits_indices, entry_state], [logits, next_token, state])
        builder.function(
            "decode_layer",
            decode_parameters,
            [decode_output, decode_updated_state],
            attrs={
                "calling_convention": "device",
                "noinline": True,
                "reusable": True,
            },
        )
        return verify_module(
            attach_import_source_locations(
                builder.build(entry="main"),
                architecture="LlamaForCausalLM",
                revision=self.revision,
            ))
