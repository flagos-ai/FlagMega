# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the full decoder model and its output entry."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from flagmega.errors import ImporterError
from flagmega.importer.blocks.attention import build_rotary_embedding
from flagmega.importer.blocks.embedding import language_model_head, logits_rows, token_embedding
from flagmega.importer.core.checkpoint import (
    Checkpoint,
    TensorInfo,
    checkpoint_from_path,
)
from flagmega.importer.core.ragged import DEFAULT_RAGGED_BATCH, RaggedBatch
from flagmega.importer.core.source import attach_import_source_locations
from flagmega.importer.models.qwen3.config import _FixedTokenBatch
from flagmega.importer.models.qwen3.decoder import build_decode_body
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


class Qwen3ModelImporter:
    """Import a complete dense Qwen3 causal-LM decode step.

    The importer establishes the reusable function boundary directly: ``main``
    owns embedding, per-layer weights, LM head and sampling, while every layer
    calls one semantic ``decode_layer`` function.  Middle-end passes must
    preserve and refine that boundary; codegen is not allowed to rediscover it
    from a flattened graph.
    """

    def __init__(
        self,
        checkpoint: Checkpoint | str,
        *,
        block_size: int = 256,
        num_blocks: int = 16,
        revision: str | None = None,
        batch: RaggedBatch = DEFAULT_RAGGED_BATCH,
        native_compute_profile: str | None = None,
        execution_phase: str = "ragged",
        num_tokens: int = 1,
    ) -> None:
        from flagmega.importer.models.qwen3.importer import Qwen3LayerImporter, _reject_native_profile

        if execution_phase not in ("ragged", "decode-1", "prefill"):
            raise ImporterError("Qwen3 import supports execution_phase 'ragged', 'decode-1', or 'prefill'.")
        if type(num_tokens) is not int or (num_tokens < 2 if execution_phase == "prefill" else num_tokens != 1):
            raise ImporterError("Qwen3 fixed prefill requires at least two tokens. Other phases use num_tokens=1.")
        if num_tokens > block_size * num_blocks:
            raise ImporterError("Qwen3 fixed step exceeds the KV cache capacity.")
        self.native_compute_profile = _reject_native_profile(native_compute_profile)
        self.execution_phase = execution_phase
        self.batch = batch if execution_phase == "ragged" else _FixedTokenBatch(tokens=num_tokens)
        self.checkpoint = (
            checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        )
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.revision = revision
        self.config = Qwen3LayerImporter._parse_config(self.checkpoint.config)
        self.layer_prefixes = tuple(
            Qwen3LayerImporter._discover_layer_prefix(self.checkpoint.keys, layer)
            for layer in range(self.config.num_hidden_layers)
        )
        model_prefixes = {
            prefix[:-len(f"layers.{layer}.")]
            for layer, prefix in enumerate(self.layer_prefixes)
        }
        if len(model_prefixes) != 1:
            raise ImporterError(
                f"Qwen3 decoder layers do not share one model namespace: {sorted(model_prefixes)}."
            )
        self.model_prefix = next(iter(model_prefixes))
        self.state_config = PagedAttentionStateConfig(
            self.config.num_hidden_layers,
            self.config.num_key_value_heads,
            self.config.head_dim,
            block_size=block_size,
            num_blocks=num_blocks,
            **self.batch.paged_options,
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
                "max_position_embeddings": config.max_position_embeddings,
                "tie_word_embeddings": config.tie_word_embeddings,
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
        fixed_step = self.execution_phase != "ragged"
        tokens = self.batch.tokens
        hidden_type = tensor_type(DType.BFLOAT16, [tokens, config.hidden_size])
        intermediate_type = tensor_type(DType.BFLOAT16, [tokens, config.intermediate_size])
        rows = self.batch.logits_rows
        head_logits_bf16_type = tensor_type(DType.BFLOAT16, [rows, config.vocab_size])
        head_logits_type = tensor_type(DType.FLOAT32, [rows, config.vocab_size])
        token_type = tensor_type(DType.INT32, [rows])
        logits_indices = None if fixed_step else builder.var("logits_indices", token_type, id="logits_indices")
        state_type = self.state_config.ref_type
        input_ids = builder.var("input_ids", tensor_type(DType.INT32, [tokens]), id="input_ids")
        positions = None if fixed_step else builder.var("positions", input_ids.type, id="positions")
        state = builder.var(
            "paged_attention_kv_cache", state_type, id="paged_attention_kv_cache"
        )
        entry_state = state

        def weight_at(
            name: str,
            key: str,
            shape: tuple[int, ...],
            *,
            node_id: str,
            rdata_group: Mapping[str, object] | None = None,
        ):
            info = self._weight_info(key, shape)
            weight = builder.weight(
                name,
                info.storage_type,
                source=info.source,
                key=key,
                id=node_id,
                metadata=(
                    {}
                    if rdata_group is None
                    else {"rdata_group": dict(rdata_group)}
                ),
            )
            if info.dtype == DType.FLOAT32:
                # GGUF keeps RMSNorm scales in F32; the kernel contract is BF16.
                weight = builder.call(
                    "tensors.cast",
                    [weight],
                    tensor_type(DType.BFLOAT16, shape),
                    id=node_id + "_bf16",
                    attrs={"dtype": DType.BFLOAT16.value},
                )
            return weight, info

        # A decode function body fixes one storage type and encoding per
        # projection, so layers sharing an encoding signature share a body.
        projections = {
            "self_attn.q_proj.weight": (config.query_size, config.hidden_size),
            "self_attn.k_proj.weight": (config.kv_size, config.hidden_size),
            "self_attn.v_proj.weight": (config.kv_size, config.hidden_size),
            "self_attn.o_proj.weight": (config.hidden_size, config.query_size),
            "mlp.gate_proj.weight": (config.intermediate_size, config.hidden_size),
            "mlp.up_proj.weight": (config.intermediate_size, config.hidden_size),
            "mlp.down_proj.weight": (config.hidden_size, config.intermediate_size),
        }
        signatures, layer_signatures, layer_encodings = {}, [], []
        for layer, prefix in enumerate(self.layer_prefixes):
            encodings, storage = {}, {}
            for name, shape in projections.items():
                info = self._weight_info(prefix + name, shape)
                encodings[name] = info.quant_type
                storage[name] = info.storage_type
            if encodings["mlp.gate_proj.weight"] != encodings["mlp.up_proj.weight"]:
                raise ImporterError("Qwen3 native MLP requires matching GGUF encodings for gate and up projections.")
            signature = tuple(encodings.values())
            signatures.setdefault(signature, {"encodings": encodings, "storage": storage, "layers": []})
            signatures[signature]["layers"].append(layer)
            layer_signatures.append(signature)
            layer_encodings.append(encodings)
        # The signature covering the most layers keeps the plain name.
        variants = sorted(signatures.values(), key=lambda variant: (-len(variant["layers"]), variant["layers"][0]))
        for index, variant in enumerate(variants):
            variant["name"] = "decode_layer" if index == 0 else f"decode_layer_{index}"

        def layer_group(layer: int, name: str) -> dict[str, object]:
            # A readonly group holds one physical type and dense indices, so
            # layers whose encoding differs join their own per-encoding group.
            encoding = layer_encodings[layer].get(name)
            peers = [peer for peer, encodings in enumerate(layer_encodings) if encodings.get(name) == encoding]
            return {
                "name": f"qwen3.layer.{name}" + ("" if encoding is None else f"[{encoding}]"),
                "index": peers.index(layer),
                "count": len(peers),
            }
        embedding_weight, embedding_info = weight_at(
            "embed_tokens.weight",
            self.model_prefix + "embed_tokens.weight",
            (config.vocab_size, config.hidden_size),
            node_id="w_embed_tokens_weight",
        )
        hidden = token_embedding(
            builder, input_ids, embedding_weight, hidden_type, padding_idx=config.padding_idx,
            weight_encoding=embedding_info.quant_type,
        )

        # nncase/HuggingFace: positions belong to the token step and are
        # shared across layers. Cache writes do not advance the step until
        # the final decoder call, so this read must precede that call chain.
        position_embeddings = build_rotary_embedding(
            builder, prefix="main", value=hidden, config=config,
            **({"state": entry_state} if fixed_step else {"positions": positions}),
        )


        decode_bodies = {
            variant["name"]: build_decode_body(
                builder, variant["name"], variant["encodings"], variant["storage"],
                config=config, fixed_step=fixed_step, hidden_type=hidden_type,
                intermediate_type=intermediate_type, state_type=state_type, position_embeddings=position_embeddings,
            )
            for variant in variants
        }

        for layer, layer_prefix in enumerate(self.layer_prefixes):
            prefix = f"layer_{layer}"

            def layer_weight(
                name: str, shape: tuple[int, ...], *, layer=layer, layer_prefix=layer_prefix, prefix=prefix
            ):
                return weight_at(
                    f"layers.{layer}.{name}",
                    layer_prefix + name,
                    shape,
                    node_id=f"w_{prefix}_{name.replace('.', '_')}",
                    rdata_group=layer_group(layer, name),
                )[0]

            input_norm_weight = layer_weight(
                "input_layernorm.weight", (config.hidden_size,)
            )
            q_weight = layer_weight(
                "self_attn.q_proj.weight", (config.query_size, config.hidden_size)
            )
            k_weight = layer_weight(
                "self_attn.k_proj.weight", (config.kv_size, config.hidden_size)
            )
            v_weight = layer_weight(
                "self_attn.v_proj.weight", (config.kv_size, config.hidden_size)
            )
            q_norm_weight = layer_weight("self_attn.q_norm.weight", (config.head_dim,))
            k_norm_weight = layer_weight("self_attn.k_norm.weight", (config.head_dim,))
            o_weight = layer_weight(
                "self_attn.o_proj.weight", (config.hidden_size, config.query_size)
            )
            post_norm_weight = layer_weight(
                "post_attention_layernorm.weight", (config.hidden_size,)
            )
            gate_weight = layer_weight(
                "mlp.gate_proj.weight", (config.intermediate_size, config.hidden_size)
            )
            up_weight = layer_weight(
                "mlp.up_proj.weight", (config.intermediate_size, config.hidden_size)
            )
            down_weight = layer_weight(
                "mlp.down_proj.weight", (config.hidden_size, config.intermediate_size)
            )
            layer_id = builder.call(
                "builtin.scalar_const",
                [],
                tensor_type(DType.INT32, []),
                id=f"{prefix}_id",
                attrs={"value": layer},
            )
            advance = ()
            if fixed_step:
                advance = (builder.call(
                    "builtin.scalar_const", [], tensor_type(DType.BOOL, ()),
                    id=f"{prefix}_advance", attrs={"value": layer + 1 == config.num_hidden_layers},
                ),)
            call = builder.call(
                "builtin.call",
                [
                    hidden,
                    state,
                    input_norm_weight,
                    q_weight,
                    k_weight,
                    v_weight,
                    q_norm_weight,
                    k_norm_weight,
                    o_weight,
                    post_norm_weight,
                    gate_weight,
                    up_weight,
                    down_weight,
                    layer_id,
                    *position_embeddings,
                    *advance,
                ],
                TupleType((hidden_type, state_type)),
                id=f"{prefix}_decode_layer_call",
                effect=effect("read_write", "paged_attention_kv_cache"),
                attrs={"callee": signatures[layer_signatures[layer]]["name"]},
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
                id=(
                    "updated_state"
                    if layer + 1 == config.num_hidden_layers
                    else f"{prefix}_updated_state"
                ),
                attrs={"index": 1},
            )

        final_norm_weight = weight_at(
            "norm.weight",
            self.model_prefix + "norm.weight",
            (config.hidden_size,),
            node_id="w_norm_weight",
        )[0]
        head_hidden_type = tensor_type(DType.BFLOAT16, [rows, config.hidden_size])
        head_input = self._lm_head_input(builder, hidden, head_hidden_type, logits_indices)
        final_hidden = builder.call(
            "nn.rms_norm",
            [head_input, final_norm_weight],
            head_hidden_type,
            id="final_norm",
            attrs={"epsilon": config.epsilon, "weight_bias": 0.0},
        )
        if config.tie_word_embeddings:
            lm_head_weight, lm_head_info = embedding_weight, embedding_info
        else:
            lm_head_weight, lm_head_info = weight_at(
                "lm_head.weight",
                "lm_head.weight",
                (config.vocab_size, config.hidden_size),
                node_id="w_lm_head_weight",
            )
        logits = language_model_head(
            builder, final_hidden, lm_head_weight, output_type=head_logits_type,
            dense_output_type=head_logits_bf16_type, weight_encoding=lm_head_info.quant_type,
        )
        self._finish_entry(builder, input_ids, positions, logits_indices, entry_state, state, logits, token_type)
        for name, (parameters, outputs) in decode_bodies.items():
            builder.function(
                name,
                parameters,
                outputs,
                attrs={
                    "calling_convention": "device",
                    "noinline": True,
                    "reusable": True,
                },
            )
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

    def _lm_head_input(self, builder, hidden, output_type, logits_indices):
        if self.execution_phase == "prefill":
            tokens = self.batch.tokens
            return builder.call(
                "tensors.slice", [hidden], output_type, id="select_logits_hidden",
                attrs={"axes": (0,), "starts": (tokens - 1,), "ends": (tokens,), "steps": (1,)},
            )
        if logits_indices is None:
            return hidden
        return logits_rows(builder, hidden, logits_indices, output_type)

    def _finish_entry(self, builder, input_ids, positions, logits_indices, entry_state, state, logits, token_type):
        outputs = [logits]
        if self.execution_phase != "prefill":
            outputs.append(builder.call("nn.greedy_sample", [logits], token_type, id="next_token"))
        parameters = (
            [input_ids, entry_state] if positions is None else [input_ids, positions, logits_indices, entry_state]
        )
        builder.function("main", parameters, [*outputs, state])

    def _weight_info(self, key: str, shape: tuple[int, ...]) -> TensorInfo:
        from flagmega.importer.models.qwen3.importer import NATIVE_ENCODINGS

        info = self.checkpoint.tensor_info(key)
        if info.shape != shape:
            raise ImporterError(f"Tensor {key!r} must have shape {shape}, got {info.shape}.")
        if info.quant_type is not None:
            if info.quant_type not in NATIVE_ENCODINGS:
                raise ImporterError(f"Tensor {key!r} uses unsupported GGUF encoding {info.quant_type!r}; "
                                    f"FlagMega natively decodes {list(NATIVE_ENCODINGS)}.")
            return info
        dense = info.dtype == DType.BFLOAT16 or (len(shape) == 1 and info.dtype == DType.FLOAT32)
        if not dense:
            raise ImporterError(f"Tensor {key!r} must use {DType.BFLOAT16.value}, got {info.dtype.value}.")
        return info
