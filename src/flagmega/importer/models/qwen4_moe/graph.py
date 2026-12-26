# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the typed decoder graph and bind its layer weights."""

from __future__ import annotations

import os
from collections import Counter

from flagmega.importer.models.qwen4_moe.decoder import (
    PREFILL_MIN_TOKENS,
    dense_shared_expert,
    full_attention,
    hyper_inject,
    hyper_mix,
    int8_block_k,
    linear,
    linear_attention,
    nvfp4_route_apply,
    nvfp4_route_plan,
    ple,
)
from flagmega.importer.models.qwen4_moe.graph_weights import _GraphWeights
from flagmega.importer.models.qwen4_moe.ple_staging import packed_ple_row_bytes
from flagmega.importer.models.qwen4_moe.profiles import _HYBRID_BF16_PROJECTIONS
from flagmega.ir import DType, F, Module, TupleType, effect, tensor_type


class _Qwen4MoeGraph(_GraphWeights, Module):
    def __init__(self, importer, *, metadata):
        super().__init__(dialect="high_level", stage="imported", entry="main", metadata=metadata)
        self.importer = importer
        self.config = importer.config
        self._share_mlp = importer.dflash_verify and importer.expert_bank is not None
        self._screen_head = "int8_head_weight_layout" in metadata
        self._screen_head_mode = (
            "dp4a_3_3_2"
            if metadata.get("int8_head_weight_layout") == "int8_dp4a_3_3_2"
            else bool(self._screen_head)
        )
        self._bf16_qsa_norms = (
            importer.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_QSA_BF16_NORMS") == "1"
        )
        self._preactivate_experts = (
            importer.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_PREACTIVATE_NVFP4") == "1"
        )


    def decoder(self, kind, rotary_type, *, native_types=None, suffix="", deferred=False):
        importer = self.importer
        c = self.config
        is_linear = kind == "linear_attention"
        name = ("decode_linear" if is_linear else "decode_qsa") + suffix
        if deferred:
            name += "_deferred"
        params = []

        def parameter(key, type_, encoding=None):
            metadata = {"function_parameter": name}
            if importer.hybrid_q6k_q8 and key in _HYBRID_BF16_PROJECTIONS:
                metadata["bf16_weight_fp32_gemv"] = True
            metadata.update(self._gguf_encoding_metadata(encoding))
            node = self.input(key, type_, id=f"{name}_{key.replace('.', '_')}",
                              metadata=metadata)
            params.append(node)
            return node

        num_tokens = importer.num_tokens
        streams = parameter("streams", tensor_type(importer.activation_dtype, (importer.tokens, c.hc_width)))
        state = parameter("state", importer.gdn_ref_type if is_linear else importer.paged_config.ref_type)
        layer_id = parameter("layer_id", tensor_type("int32", ()))
        slots = tuple(parameter(f"token_state_{t}", importer.gdn_config.ref_type)
                      for t in range(num_tokens - 1)) if is_linear and 1 < num_tokens < PREFILL_MIN_TOKENS else ()
        updates = parameter("updates", importer.gdn_updates_type) if slots else None
        kept = (parameter("kept_rows", importer.kept_rows_type), parameter("gate_padding", importer.gate_padding_type)
                ) if is_linear and num_tokens >= PREFILL_MIN_TOKENS else None
        if not is_linear:
            index = parameter("index_state", importer.index_ref_type)
            advance = parameter("advance", tensor_type("bool", ()))
            cos, sin = (parameter(key, rotary_type) for key in ("cos", "sin"))
        if deferred:
            delta = parameter("prev_delta", tensor_type(importer.activation_dtype, (importer.tokens, c.hidden_size)))
            injection_type = tensor_type(importer.activation_dtype, (importer.tokens, c.hc_count))
            injection = parameter("prev_injection", injection_type)
            streams = hyper_inject(streams, delta, injection, c, round_residual_product=True)
        types = c.weight_types(kind)
        if importer.expert_bank:
            types = {key: type_ for key, type_ in types.items()
                     if not key.startswith("mlp.experts.") and key != "mlp.gate.weight"
                     and not (importer.int8_fp32_streams and key.startswith("mlp.shared_expert"))}
        else:
            del types["mlp.experts.gate_up_proj"]
            for part in ("gate", "up"):
                types[f"mlp.experts.{part}_proj"] = tensor_type(
                    "bfloat16", (c.num_experts, c.intermediate_size, c.hidden_size))
        if not is_linear and not importer.pack_dense:
            del types["self_attn.indexer.index_qk_proj.weight"]
            types.update({
                "self_attn.q_proj.weight": tensor_type("bfloat16", (c.query_size, c.hidden_size)),
                "self_attn.gate_proj.weight": tensor_type("bfloat16", (c.query_size, c.hidden_size)),
                "self_attn.indexer.q_proj.weight": tensor_type(
                    "bfloat16", (c.indexer_n_heads * c.indexer_head_dim, c.hidden_size)),
                "self_attn.indexer.k_proj.weight": tensor_type("bfloat16", (c.indexer_head_dim, c.hidden_size)),
            })
        if self._share_mlp:
            types = {key: type_ for key, type_ in types.items() if not self._mlp_weight(key)}
        if native_types is not None:
            types = native_types
            weights = {key: parameter(key, type_, encoding) for key, (type_, encoding) in types.items()}
        else:
            for key, members in importer.int8_projection_groups(kind):
                if (self._share_mlp and self._mlp_weight(key)
                        or importer.int8_fp32_streams and key.startswith("mlp.shared_expert")):
                    continue
                fields = tuple(types.pop(member) for member in members)
                rows = sum(field.shape[0].fixed_value for field in fields)
                types[key] = tensor_type(fields[0].dtype, (rows, fields[0].shape[1]))
            weights = {}
            for key, type_ in types.items():
                if not importer.pack_projection(key, type_):
                    weights[key] = parameter(key, type_)
                    continue
                storage = importer.projection_storage(key, type_)
                if importer.q6_k_projection(key):
                    packed, = storage
                    weights[key] = parameter(f"{key}.q6_k", packed, "Q6_K")
                else:
                    weights[key] = tuple(
                        parameter(f"{key}.{suffix}", storage_type)
                        for suffix, storage_type in zip(("codes", "scales"), storage, strict=True)
                    )
        mixed, injection = hyper_mix(streams, weights, c, inject=True, prefix="attn_hyper_connection",
                                     name=f"{name}_attn_hc")
        taps = ((F.tensors.cast(mixed, "bfloat16", metadata={"speculative_hidden_tap": True}),)
                if importer.dflash_verify else ())
        if is_linear:
            output = linear_attention(mixed, state, layer_id, weights, c, prefix=name,
                                      packed_projection_q8_1=bool(importer.gguf and not importer.w4a16),
                                      value_head_order=(importer.gguf or {}).get("value_head_order", "grouped"),
                                      token_states=slots, updates=updates, kept=kept)
            states = (state, *slots)
        else:
            output, state, index = full_attention(mixed, state, index, layer_id, advance, cos, sin,
                                                 weights, c, prefix=name,
                                                 cache_dtype=importer.paged_config.cache_dtype,
                                                 contiguous_query_gate=importer.int8_fp32_streams,
                                                 bf16_norm_boundaries=self._bf16_qsa_norms,
                                                 qsa_query_block=importer.qsa_query_block)
            states = (state, index)
        streams = hyper_inject(streams, output, injection, c)
        results = self._decoder_mlp(streams, weights, states, name, native_types)
        results = (*results, *taps)
        self.function(name, params, results,
                      attrs={"calling_convention": "device", "noinline": True, "reusable": True})
        return name, tuple(types), tuple(result.type for result in results)

    def _decoder_mlp(self, streams, weights, states, name, native_types):
        importer, c = self.importer, self.config
        mixed, injection = hyper_mix(streams, weights, c, inject=True, prefix="mlp_hyper_connection",
                                     name=f"{name}_mlp_hc")
        if importer.int8_fp32_streams:
            results = (streams, mixed, injection, *states)
        elif importer.expert_bank:
            shared_gate = F.math.sigmoid(linear(mixed, weights["mlp.shared_expert_gate.weight"]))
            shared = dense_shared_expert(mixed, weights, shared_gate, prefix=name)
            results = (streams, mixed, injection, shared, *states)
        else:
            mlp = self._inline_experts(mixed, weights, native_types, name)
            results = (hyper_inject(streams, mlp, injection, c), *states)
        return results


    def _ple_inputs(self, prefix):
        importer, c = self.importer, self.config
        num_tokens = getattr(importer, "num_tokens", 1)
        ple_inputs = {}
        for layer in importer.ple_layers:
            rows_type = tensor_type("bfloat16", (importer.tokens, c.ple_embed_dim))
            encoding = None
            if importer.gguf and importer.enable_prefill and not importer.w4a16:
                rows_type = tensor_type("float32", (importer.tokens, c.ple_embed_dim))
            elif importer.gguf and not importer.w4a16:
                key = f"{prefix}layers.{layer}.ple.ple_embedding.weight"
                info = importer.checkpoint.tensor_info(key)
                if info.dtype is DType.FLOAT8_E4M3FN:
                    rows_type = tensor_type("float32", (num_tokens, c.ple_embed_dim))
                else:
                    row_bytes = packed_ple_row_bytes(info, c.ple_embed_dim // c.ngram_heads)
                    rows_type = tensor_type("uint8", (num_tokens * c.ngram_heads, row_bytes))
                    encoding = info.quant_type
            rows = self.input(f"ple_rows_{layer}", rows_type, id=f"ple_rows_{layer}")
            history = self.input(
                f"ple_history_{layer}", tensor_type(importer.activation_dtype, (c.ple_history, c.hc_width)),
                id=f"ple_history_{layer}",
            )
            ple_inputs[layer] = rows, history, encoding

        return ple_inputs

    def _apply_ple_layer(self, layer, layer_prefix, streams, ple_entry, kept, num_tokens):
        importer, c = self.importer, self.config
        rows, history, encoding = ple_entry
        if encoding is not None:
            head_ids = [F.builtin.splat_const(tensor_type("int32", (1,)), i)
                        for i in range(num_tokens * c.ngram_heads)]
            head_ids = head_ids[0] if len(head_ids) == 1 else F.tensors.concat(*head_ids, axis=0)
            rows = F.tensors.reshape(
                F.nn.embedding(head_ids, rows, weight_encoding=encoding, output_data_type=importer.activation_dtype),
                (num_tokens, c.ple_embed_dim),
            )
        weights = {key: self.projection_at(layer_prefix + key, type_, name=key)
                   for key, type_ in c.ple_types().items()}
        return ple(streams, rows, history, weights, c, prefix=f"layer_{layer}_ple",
                   kept_rows=kept[0] if kept else None, return_steps=True)

    def _record_dflash_tap(self, taps, layer, streams, num_tokens):
        c = self.config
        if num_tokens < PREFILL_MIN_TOKENS:
            rows_view = F.tensors.reshape(streams, (num_tokens * c.hc_count, c.hidden_size))
            taps[layer] = []
            for t in range(num_tokens):
                total = None
                for k in range(c.hc_count):
                    row = t * c.hc_count + k
                    part = F.tensors.slice(rows_view, starts=(row,), ends=(row + 1,), axes=(0,))
                    total = part if total is None else F.math.add(total, part)
                taps[layer].append(F.math.mul(
                    total, F.builtin.splat_const(total.type, 1.0 / c.hc_count),
                    name=f"dflash_tap_{layer}_{t}"))
        else:
            parts = [F.tensors.slice(streams, starts=(k * c.hidden_size,), ends=((k + 1) * c.hidden_size,),
                                     axes=(1,)) for k in range(c.hc_count)]
            total = parts[0]
            for part in parts[1:]:
                total = F.math.add(total, part)
            taps[layer] = F.math.mul(total, F.builtin.splat_const(total.type, 1.0 / c.hc_count),
                                     name=f"dflash_tap_{layer}")

    def _apply_expert_bank_layer(self, fields, weights, roots, layer):
        importer, c = self.importer, self.config
        streams, mixed, injection, *rest = fields
        router = weights["mlp.gate.weight"]
        if importer.int8_fp32_streams:
            states = rest
            shared_gate = F.math.sigmoid(linear(mixed, weights["mlp.shared_expert_gate.weight"]))
            shared = dense_shared_expert(mixed, weights, shared_gate, prefix=f"layer_{layer}")
        else:
            shared, *states = rest
        route_plan = nvfp4_route_plan(mixed, router, c, importer.expert_bank, roots, layer,
                                      fp32_router=importer.int8_fp32_streams)
        routed = nvfp4_route_apply(mixed, route_plan, importer.expert_bank.nvfp4, layer,
                                   preactivated=self._preactivate_experts)
        routed = F.tensors.cast(routed, shared.type.dtype)
        # Visit the shared branch first when the gather can overlap it.
        mlp = F.math.add(shared, routed) if importer.hybrid_q6k_q8 else F.math.add(routed, shared)
        return hyper_inject(streams, mlp, injection, c), states


    def _assemble_dflash_taps(self, taps, tap_layers, num_tokens):
        c = self.config
        if num_tokens < PREFILL_MIN_TOKENS:
            joined = F.tensors.concat(*(taps[layer][t] for t in range(num_tokens) for layer in tap_layers), axis=0)
            return F.tensors.reshape(joined, (num_tokens, len(tap_layers) * c.hidden_size), name="dflash_taps")
        return F.tensors.concat(*(taps[layer] for layer in tap_layers), axis=1, name="dflash_taps")

    def forward(self):
        importer = self.importer
        c = self.config
        num_tokens = getattr(importer, "num_tokens", 1)
        ids = self.input("input_ids", tensor_type("int32", (importer.tokens,)), id="input_ids")
        gdn = self.input("gated_delta_net_state", importer.gdn_ref_type, id="gdn_state")
        paged = self.input("paged_attention_state", importer.paged_config.ref_type, id="paged_state")
        index = self.input("qsa_index_state", importer.index_ref_type, id="qsa_index_state")
        params = [ids, gdn, paged, index]
        prefix = importer.model_prefix
        ple_inputs = self._ple_inputs(prefix)
        params.extend(value for rows, history, _ in ple_inputs.values() for value in (rows, history))

        if importer.host_token_embedding:
            embedding_dtype = "float32" if importer.gguf else "bfloat16"
            hidden = self.input("token_embedding_row", tensor_type(embedding_dtype, (importer.tokens, c.hidden_size)),
                                id="token_embedding_row")
            params.append(hidden)

        roots = {}
        if importer.expert_bank:
            for name, root in importer.expert_bank.roots.items():
                if name != "stage_base":
                    roots[name] = self.input(name, tensor_type(root.dtype, root.shape), id=name)
            params.extend(roots.values())

        token_slots = [self.input(f"gdn_token_state_{t}", importer.gdn_config.ref_type, id=f"gdn_token_state_{t}")
                       for t in range(num_tokens - 1 if 1 < num_tokens < PREFILL_MIN_TOKENS else 0)]
        params.extend(token_slots)
        updates = (self.input("gdn_updates", importer.gdn_updates_type, id="gdn_updates"),) if token_slots else ()
        params.extend(updates)
        kept = () if num_tokens < PREFILL_MIN_TOKENS else (
            self.input("kept_rows", importer.kept_rows_type, id="kept_rows"),
            self.input("gate_padding", importer.gate_padding_type, id="gate_padding"))
        params.extend(kept)

        embedding_key = prefix + "embed_tokens.weight"
        embedding_type = tensor_type("bfloat16", (c.vocab_size, c.hidden_size))
        if not importer.host_token_embedding:
            embedding = self.weight_at(embedding_key, embedding_type)
            hidden = F.nn.embedding(ids, embedding, padding_idx=c.padding_idx, name="token_embedding",
                                    weight_encoding=embedding.metadata.get("gguf_encoding"),
                                    output_data_type=(importer.activation_dtype
                                                      if embedding.metadata.get("gguf_encoding") else None))
        streams = F.tensors.reshape(
            F.tensors.broadcast_to(F.tensors.reshape(hidden, (importer.tokens, 1, c.hidden_size)),
                                   shape=(importer.tokens, c.hc_count, c.hidden_size),
                                   output_dtype=DType.FLOAT32 if importer.int8_fp32_streams else None),
            (importer.tokens, c.hc_width), name="initial_streams")
        cos, sin = None, None
        if importer.counts["full_attention"]:
            cos, sin = F.tensors.get_items(
                F.nn.rotary_embedding(hidden, paged, head_dim=c.rotary_dim, theta=c.rope_theta,
                                      name="position_embeddings"), 0, 1, name_prefix="main_rotary")
        rotary = cos.type if cos is not None else None
        decoders = {}
        mlp_type = None
        pending = ()
        next_history = []
        history_steps = []
        taps = {}
        tap_layers = (
            getattr(importer, "dflash_tap_layers", ())
            if num_tokens > 1 and len(importer.layers) == c.num_hidden_layers else ()
        )
        indices = Counter()
        for layer in importer.layers:
            kind = c.layer_types[layer]
            layer_prefix = f"{prefix}layers.{layer}."
            if layer in ple_inputs:
                if pending:
                    streams = hyper_inject(streams, *pending, c, round_residual_product=True)
                    pending = ()
                streams, history, steps = self._apply_ple_layer(
                    layer, layer_prefix, streams, ple_inputs[layer], kept, num_tokens,
                )
                next_history.append(history)
                if steps is not None:
                    history_steps.append(steps)
            ordinal = indices[kind]
            indices[kind] += 1
            layer_id = F.builtin.scalar_const(tensor_type("int32", ()), ordinal, name=f"layer_{layer}_state_id")
            is_linear = kind == "linear_attention"
            states = (gdn,) if is_linear else (paged, index)
            args = [streams, states[0], layer_id]
            if is_linear:
                args.extend((*token_slots, *updates, *kept))
            else:
                advance = F.builtin.scalar_const(tensor_type("bool", ()),
                                                 indices[kind] == importer.counts[kind])
                args.extend((index, advance, cos, sin))
            args.extend(pending)
            decoder, weight_keys, result_types, weights = self._layer_decoder_and_weights(
                decoders, kind, layer_prefix, ordinal, layer, rotary, deferred=bool(pending),
            )
            for key in weight_keys:
                weight = weights[key]
                args.extend(weight if isinstance(weight, tuple) else (weight,))
            resource = "gated_delta_net_state" if is_linear else "paged_attention_kv_cache"
            call = F.builtin.call(*args, callee=decoder, result_type=TupleType(result_types),
                                  effect=effect("read_write", resource), name=f"layer_{layer}_call",
                                  metadata={"layer_index": layer, "state_layer_index": ordinal})
            fields = F.tensors.get_items(call, *range(len(result_types)), name_prefix=f"layer_{layer}")
            if importer.dflash_verify:
                *fields, tap = fields
                taps[layer] = tap
            streams, states, pending, mlp_type = self._layer_mlp(fields, weights, roots, layer, mlp_type)
            if is_linear:
                gdn, *token_slots = states
            else:
                paged, index = states
            if layer in tap_layers:
                self._record_dflash_tap(taps, layer, streams, num_tokens)

        if num_tokens > 1:
            logits, token = self._decode_head(streams, prefix)
            hidden_streams = (F.tensors.reshape(streams, (num_tokens, c.hc_width), name="hidden_streams"),)
            if tap_layers:
                hidden_streams += (self._assemble_dflash_taps(taps, tap_layers, num_tokens),)
            self.function("main", params, (logits, token, gdn, paged, index, *next_history,
                                           *token_slots, *history_steps, *hidden_streams))
        else:
            self._finish(params, prefix, streams, (gdn, paged, index, *next_history), taps, pending)


    def _finish(self, params, prefix, streams, state, taps, pending):
        importer = self.importer
        auxiliary = ()
        if importer.dflash_verify:
            hidden = self._head_input(streams, prefix, pending=pending)
            streams = F.tensors.slice(hidden, starts=(-1,), ends=(None,), axes=(0,), name="last_hidden")
            tap_output = F.tensors.concat(*(taps[layer] for layer in importer.dflash_taps), axis=1, name="dflash_taps")
            auxiliary = (tap_output, hidden)
        elif importer.enable_prefill:
            streams = F.tensors.slice(streams, starts=(-1,), ends=(None,), axes=(0,), name="last_streams")
        logits, token = self._decode_head(streams, prefix, mixed=bool(auxiliary))
        self.function("main", params, (logits, token, *state, *auxiliary))

    def _head_input(self, streams, prefix, *, pending=()):
        c = self.config
        if pending:
            streams = hyper_inject(streams, *pending, c, round_residual_product=True)
        mixer = {key: self.projection_at(prefix + key, type_, name=key)
                 for key, type_ in c.hc_types("hyper_connection_mixer", inject=False).items()}
        hidden, _ = hyper_mix(streams, mixer, c, inject=False, prefix="hyper_connection_mixer")
        return hidden

    def _decode_head(self, streams, prefix, *, mixed=False):
        importer, c = self.importer, self.config
        num_tokens = getattr(importer, "num_tokens", 1)
        embedding_key = prefix + "embed_tokens.weight"
        embedding_type = tensor_type("bfloat16", (c.vocab_size, c.hidden_size))
        hidden = streams if mixed else self._head_input(streams, prefix)
        if c.tie_word_embeddings and not importer.host_token_embedding:
            head = self.weight_at(embedding_key, embedding_type)
        else:
            head_key = embedding_key if c.tie_word_embeddings else "lm_head.weight"
            head = self.projection_at(head_key, embedding_type, name="lm_head.weight")
        if importer.lm_head_encoding == "Q6_K":
            hidden = F.tensors.cast(hidden, "float32")
        if self._screen_head:
            logits = F.math.block_scaled_matmul(
                hidden, *head, weight_block_n=1, weight_block_k=int8_block_k(*head),
                activation_quantization="none", output_data_type="float32",
                int8_plane_screen=self._screen_head_mode, name="logits")
        else:
            if num_tokens >= PREFILL_MIN_TOKENS:
                hidden = F.tensors.slice(hidden, starts=(num_tokens - 1,), ends=(num_tokens,), axes=(0,))
            logits = linear(hidden, head, output_dtype="float32", name="logits", matrix_cores=False)
        token = F.nn.greedy_sample(logits, name="next_token")
        return logits, token
