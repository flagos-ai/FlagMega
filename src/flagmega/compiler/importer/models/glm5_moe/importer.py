# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Supported GLM-5.3-Flash single-layer text decode subset.

Imports one ``deepseek_sparse_attention`` or sparse-MLP KDA layer past
``first_k_dense_replace``. It intentionally rejects native mHC/DSA/FP8 model
features until their full contracts are implemented. Weight names follow the
published Hugging Face checkpoint.
"""

from __future__ import annotations

from pathlib import Path

from flagmega.compiler.importer.core.checkpoint import DirectoryCheckpoint
from flagmega.compiler.importer.core.source import attach_import_source_locations
from flagmega.compiler.importer.models.glm5_moe.config import Glm5MoeConfig
from flagmega.compiler.importer.models.glm5_moe.decoder import (
    build_kda_attention,
    build_mla_attention,
    build_moe,
    linear,
    rms_norm,
)
from flagmega.errors import ImporterError
from flagmega.ir import (
    BankField,
    F,
    Module,
    ParameterBankSchema,
    TupleType,
    effect,
    tensor_type,
    verify_module,
)
from flagmega.ir.schemas.states.dsa_indexer import DsaIndexerStateConfig
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig


def _kda_conv_weight(weights, config, *, name):
    """Assemble the depthwise conv weight as ``[3, heads, head_dim, kernel]``.

    The published checkpoint stores three independent ``[heads*head_dim, 1,
    kernel]`` tensors.  Each is reshaped in place to ``[1, heads, head_dim,
    kernel]`` and only the leading *part* axis is joined, so the head axis stays
    a single contiguous range per part — the property a head split needs.
    Flattening q|k|v onto one channel axis instead would interleave the parts.
    """

    parts = tuple(
        F.tensors.reshape(weights.pop(f"self_attn.{part}_conv1d.weight"),
                          (1, config.kda_num_heads, config.kda_head_dim, config.kda_conv_kernel_size),
                          name=f"{name}_{part}")
        for part in ("q", "k", "v"))
    return F.tensors.concat(*parts, axis=0, name=name)


class Glm5MoeImporter:
    """Import text inference for one GLM-5.3-Flash sparse-MLA MoE layer."""

    kind = "mla_attention"

    def __init__(self, checkpoint, *, layer=None, revision=None, block_size=256, num_blocks=16):
        self.checkpoint = DirectoryCheckpoint(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        self.config = Glm5MoeConfig.parse(self.checkpoint.config)
        self.tokens = 1
        self.revision = revision
        c = self.config
        if layer is None:
            layer = next((index for index in range(c.num_hidden_layers)
                          if c.layer_types[index] == "deepseek_sparse_attention"
                          and c.mlp_layer_types[index] == "sparse"), None)
            if layer is None:
                raise ImporterError("GLM-5.3 Flash checkpoint has no sparse MLA layer to import.")
        if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < c.num_hidden_layers:
            raise ImporterError("GLM-5.3 Flash requested layer is out of range.")
        kind = c.layer_types[layer]
        if kind == "linear_attention":
            if c.mlp_layer_types[layer] != "sparse":
                raise ImporterError(
                    "GLM-5.3 Flash dense-MLP layers (0-2) are KDA-attention; the dense-MLP decoder "
                    "kind is not imported yet — pick a sparse-MLP layer past first_k_dense_replace.")
            self.kind = "linear_attention"
        elif kind == "deepseek_sparse_attention" and c.mlp_layer_types[layer] == "sparse":
            self.kind = "mla_attention"
        else:
            raise ImporterError(f"GLM-5.3 Flash layer {layer} kind {kind!r} is not importable.")
        self.layer = layer
        prefixes = tuple(prefix for prefix in ("model.language_model.", "model.")
                         if prefix + "embed_tokens.weight" in self.checkpoint.keys)
        if len(prefixes) != 1:
            raise ImporterError("GLM-5.3 Flash checkpoint must have one unambiguous text embedding prefix.")
        self.model_prefix = prefixes[0]
        self.paged_config = (PagedAttentionStateConfig(1, c.num_attention_heads, c.qk_nope_head_dim,
                                                       block_size=block_size, num_blocks=num_blocks)
                             if self.kind == "mla_attention" else None)

    def import_module(self):
        c = self.config
        importer = self
        metadata = {
            "architecture": "Glm5NextForConditionalGeneration",
            "model_type": "glm5_next_text",
            "scope": "text-decoder",
            "revision": self.revision,
            "model_prefix": self.model_prefix,
            "imported_layer_indices": (self.layer, ),
            "layer_types": (c.layer_types[self.layer], ),
            "hidden_size": c.hidden_size,
            "vocab_size": c.vocab_size,
            "num_experts": c.num_experts,
            "num_experts_per_tok": c.num_experts_per_tok,
            "routed_scaling_factor": c.routed_scaling_factor,
            "swiglu_limit": c.swiglu_limit,
            "numerical_contract": "nncase",
            "storage_dtype": "bfloat16",
            "kda_num_heads": c.kda_num_heads,
            "kda_head_dim": c.kda_head_dim,
            "kda_conv_kernel_size": c.kda_conv_kernel_size,
        }

        class Graph(Module):

            def weight_at(self, key, value_type, *, group=None):
                try:
                    info = importer.checkpoint.tensor_info(key)
                except KeyError as error:
                    raise ImporterError(
                        f"GLM-5.3 Flash checkpoint is missing required tensor {key!r}; "
                        "the supported importer contract uses packed BF16 layer tensors."
                    ) from error
                expected = tuple(dim.fixed_value for dim in value_type.shape)
                if info.shape != expected or info.dtype != value_type.dtype:
                    raise ImporterError(
                        f"Tensor {key!r} requires {value_type.dtype.value}{expected}; got "
                        f"{info.dtype.value}{info.shape}."
                    )
                return self.weight(key, value_type, key=key, source=info.source, id="w_" + key.replace(".", "_"),
                                   metadata={} if group is None else {"rdata_group": group})

            def decoder(self, state_types):
                name = f"decode_{importer.kind}"
                params = []

                def parameter(key, value_type):
                    node = self.input(key, value_type, id=f"{name}_{key.replace('.', '_')}",
                                      metadata={"function_parameter": name})
                    params.append(node)
                    return node

                hidden = parameter("hidden", tensor_type("bfloat16", (importer.tokens, c.hidden_size)))
                states = [parameter(f"state_{index}", state_type)
                          for index, state_type in enumerate(state_types)]
                types = c.weight_types(importer.kind)
                # Offline splits of the stacked expert bank and the per-head
                # [k, v] kv_b rows belong to main's constant island, outside
                # the shared decoder's runtime dataflow.
                del types["mlp.experts.gate_up_proj"]
                types["mlp.experts.gate_proj"] = tensor_type("bfloat16",
                                                             (c.num_experts, c.moe_intermediate_size, c.hidden_size))
                types["mlp.experts.up_proj"] = types["mlp.experts.gate_proj"]

                if importer.kind == "mla_attention":
                    del types["self_attn.kv_b_proj.weight"]
                    types["self_attn.k_b_proj"] = tensor_type("bfloat16",
                                                              (c.num_attention_heads * c.qk_nope_head_dim,
                                                               c.kv_lora_rank))
                    types["self_attn.v_b_proj"] = tensor_type("bfloat16", (c.num_attention_heads * c.v_head_dim,
                                                                           c.kv_lora_rank))
                else:
                    # The per-channel decay maps are offline weight transforms
                    # in main's constant island; the decoder consumes ready
                    # (1, heads, head_dim) FP32 maps with no broadcasts.
                    for conv_key in ("self_attn.q_conv1d.weight", "self_attn.k_conv1d.weight",
                                     "self_attn.v_conv1d.weight"):
                        del types[conv_key]
                    del types["self_attn.dt_bias"]
                    del types["self_attn.A_log"]
                    types["self_attn.conv1d.weight"] = tensor_type(
                        "bfloat16", (3, c.kda_num_heads, c.kda_head_dim, c.kda_conv_kernel_size))
                    types["self_attn.dt_bias_map"] = tensor_type(
                        "float32", (1, c.kda_num_heads, c.kda_head_dim))
                    types["self_attn.decay_rate_map"] = tensor_type(
                        "float32", (1, c.kda_num_heads, c.kda_head_dim))
                weights = {key: parameter(key, value_type) for key, value_type in types.items()}
                normalized = rms_norm(hidden, weights["input_layernorm.weight"], c.epsilon, name=f"{name}_input_norm")
                if importer.kind == "mla_attention":
                    layer_id = parameter("layer_id", tensor_type("int32", ()))
                    advance = parameter("advance_sequence", tensor_type("bool", ()))
                    attention, updated, _, _ = build_mla_attention(normalized, states[0], layer_id, advance, weights, c,
                                                                    prefix=name)
                    outputs = (updated, )
                else:
                    attention, conv_out, rec_out = build_kda_attention(normalized, states[0], states[1], weights, c,
                                                                      prefix=name)
                    outputs = (conv_out, rec_out)
                residual = F.math.add(hidden, attention, name=f"{name}_attention_residual")
                normalized = rms_norm(residual, weights["post_attention_layernorm.weight"], c.epsilon,
                                      name=f"{name}_post_norm")
                output = F.math.add(residual, build_moe(normalized, weights, c, prefix=name), name=f"{name}_output")
                self.function(name, params, (output, *outputs),
                              attrs={"calling_convention": "device", "noinline": True, "reusable": True})
                return name, tuple(types)

            def forward(self):
                ids = self.input("input_ids", tensor_type("int32", (importer.tokens, )), id="input_ids")
                if importer.kind == "mla_attention":
                    paged = self.input("paged_attention_state", importer.paged_config.ref_type, id="paged_state")
                    state_args = [paged]
                    state_types = [paged.type]
                else:
                    conv = self.input(
                        "kda_conv_state",
                        tensor_type("bfloat16", (3, c.kda_num_heads, c.kda_head_dim,
                                                 c.kda_conv_kernel_size - 1)),
                        id="kda_conv_state")
                    rec = self.input(
                        "kda_recurrent_state",
                        tensor_type("float32", (1, c.kda_num_heads, c.kda_head_dim, c.kda_head_dim)),
                        id="kda_recurrent_state")
                    state_args = [conv, rec]
                    state_types = [conv.type, rec.type]
                name, keys = self.decoder(state_types)
                embedding = self.weight_at(importer.model_prefix + "embed_tokens.weight",
                                           tensor_type("bfloat16", (c.vocab_size, c.hidden_size)))
                hidden = F.nn.embedding(ids, embedding, padding_idx=c.padding_idx, name="token_embedding")
                weights = {
                    key: self.weight_at(f"{importer.model_prefix}layers.{importer.layer}.{key}", value_type)
                    for key, value_type in c.weight_types(importer.kind).items()
                }
                stacked = weights.pop("mlp.experts.gate_up_proj")
                for part, begin in (("gate", 0), ("up", c.moe_intermediate_size)):
                    weights[f"mlp.experts.{part}_proj"] = F.tensors.slice(
                        stacked, starts=(begin, ), ends=(begin + c.moe_intermediate_size, ), axes=(1, ),
                        name=f"layer_{importer.layer}_expert_{part}")

                if importer.kind == "linear_attention":
                    # Constant-island weight transforms: exp(A_log) broadcast to
                    # a per-channel decay map and the dt_bias row reshaped to
                    # head layout — the published exp(A_log)·(g + dt_bias)
                    # gate math with no weight-side broadcasts at runtime.
                    heads, dim = c.kda_num_heads, c.kda_head_dim
                    weights["self_attn.conv1d.weight"] = _kda_conv_weight(
                        weights, c, name=f"layer_{importer.layer}_qkv_conv_weight")
                    a_log = weights.pop("self_attn.A_log")
                    dt_bias = weights.pop("self_attn.dt_bias")
                    decay_rate = F.math.exp(a_log, name=f"layer_{importer.layer}_exp_a_log")
                    weights["self_attn.decay_rate_map"] = F.tensors.broadcast_to(
                        F.tensors.reshape(decay_rate, (1, heads, 1),
                                          name=f"layer_{importer.layer}_decay_col"),
                        shape=(1, heads, dim), name=f"layer_{importer.layer}_decay_rate_map")
                    weights["self_attn.dt_bias_map"] = F.tensors.reshape(
                        dt_bias, (1, heads, dim), name=f"layer_{importer.layer}_dt_bias_map")
                if importer.kind == "mla_attention":
                    # Regroup the checkpoint's per-head [k, v] kv_b rows into one
                    # all-k weight and one all-v weight; a pure row permutation of
                    # the same dot products, done offline in the constant island.
                    kv_b = weights.pop("self_attn.kv_b_proj.weight")
                    head_span = c.qk_nope_head_dim + c.v_head_dim
                    cols = kv_b.type.shape[-1].fixed_value
                    grouped = F.tensors.reshape(
                        kv_b, (c.num_attention_heads, head_span, cols),
                        name=f"layer_{importer.layer}_kv_b_grouped",
                    )
                    k_rows = F.tensors.reshape(
                        F.tensors.slice(grouped, starts=(0,), ends=(c.qk_nope_head_dim,), axes=(1,)),
                        (c.num_attention_heads * c.qk_nope_head_dim, cols),
                        name=f"layer_{importer.layer}_k_regrouped",
                    )
                    v_rows = F.tensors.reshape(
                        F.tensors.slice(grouped, starts=(c.qk_nope_head_dim,), ends=(head_span,), axes=(1,)),
                        (c.num_attention_heads * c.v_head_dim, cols),
                        name=f"layer_{importer.layer}_v_regrouped",
                    )
                    weights["self_attn.k_b_proj"] = k_rows
                    weights["self_attn.v_b_proj"] = v_rows
                if importer.kind == "mla_attention":
                    # Decoder parameter order: hidden, state, weights, layer_id, advance.
                    layer_id = F.builtin.scalar_const(tensor_type("int32", ()), 0, name="layer_state_id")
                    advance = F.builtin.scalar_const(tensor_type("bool", ()), True, name="advance_sequence")
                    args = [hidden, *state_args, *(weights[key] for key in keys), layer_id, advance]
                    result_type = TupleType((hidden.type, paged.type))
                else:
                    args = [hidden, *state_args, *(weights[key] for key in keys)]
                    result_type = TupleType((hidden.type, conv.type, rec.type))
                call = F.builtin.call(*args,
                                      callee=name,
                                      result_type=result_type,
                                      effect=effect("read_write", "paged_attention_kv_cache")
                                      if importer.kind == "mla_attention" else effect("pure"),
                                      name=f"layer_{importer.layer}_call",
                                      metadata={"layer_index": importer.layer, "state_layer_index": 0})
                if importer.kind == "mla_attention":
                    hidden, paged = F.tensors.get_items(call, 0, 1, name_prefix=f"layer_{importer.layer}")
                    state_outputs = (paged, )
                else:
                    hidden, conv, rec = F.tensors.get_items(call, 0, 1, 2, name_prefix=f"layer_{importer.layer}")
                    state_outputs = (conv, rec)
                norm_weight = self.weight_at(importer.model_prefix + "norm.weight",
                                             tensor_type("bfloat16", (c.hidden_size, )))
                hidden = rms_norm(hidden, norm_weight, c.epsilon, name="final_norm")
                lm_head = embedding if c.tie_word_embeddings else self.weight_at(
                    "lm_head.weight", tensor_type("bfloat16", (c.vocab_size, c.hidden_size)))
                logits = linear(hidden, lm_head, output_dtype="float32", name="logits")
                token = F.nn.greedy_sample(logits, name="next_token")
                self.function("main", (ids, *state_args), (logits, token, *state_outputs))

        graph = Graph(dialect="high_level", stage="imported", entry="main", metadata=metadata).build()
        return verify_module(
            attach_import_source_locations(graph, architecture=metadata["architecture"], revision=self.revision))


class Glm5MoeModelImporter:
    """Import the complete supported BF16 GLM text decoder.

    The layer schedule and state ownership are derived from ``config.json``:
    KDA layers own independent convolution/recurrent tensor states, while all
    MLA layers share one paged-cache reference with a local MLA layer index.
    This keeps the model ABI independent of the published 45-layer cadence and
    also makes reduced fixtures exercise the same graph shape.
    """

    def __init__(self, checkpoint, *, revision=None, block_size=256, num_blocks=16):
        self.checkpoint = DirectoryCheckpoint(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        self.config = Glm5MoeConfig.parse(self.checkpoint.config, allow_mhc=True)
        self.tokens = 1
        self.revision = revision
        c = self.config
        self.layers = tuple(range(c.num_hidden_layers))
        self.mla_layers = tuple(index for index in self.layers if c.layer_types[index] == "deepseek_sparse_attention")
        self.kda_layers = tuple(index for index in self.layers if c.layer_types[index] == "linear_attention")
        self.full_indexer_layers = tuple(index for index in self.mla_layers
                                        if c.indexer_types and c.indexer_types[index] == "full")
        self.dsa_config = (DsaIndexerStateConfig(
            self.full_indexer_layers, block_size * num_blocks, c.index_head_dim,
            c.index_topk + (c.index_kpool - 1 if c.index_kpool_always_select_tail else 0))
                           if c.indexer_types else None)
        prefixes = tuple(prefix for prefix in ("model.language_model.", "model.")
                         if prefix + "embed_tokens.weight" in self.checkpoint.keys)
        if len(prefixes) != 1:
            raise ImporterError("GLM-5.3 Flash checkpoint must have one unambiguous text embedding prefix.")
        self.model_prefix = prefixes[0]
        self.paged_config = PagedAttentionStateConfig(
            max(1, len(self.mla_layers)), c.num_attention_heads, c.qk_nope_head_dim,
            block_size=block_size, num_blocks=num_blocks)

    def parameter_bank_schema(self, layers, keys, *, name):
        """Build a verified checkpoint-row schema for one repeated layer family.

        This helper is deliberately metadata-first: it rejects shape/dtype
        drift before a future structured importer creates a ``For`` body. The
        current layer families with mutable state use separate state contracts
        and must opt in explicitly rather than being silently flattened into a
        bank.
        """
        layers = tuple(int(layer) for layer in layers)
        keys = tuple(str(key) for key in keys)
        if not layers or not keys or any(layer not in self.layers for layer in layers):
            raise ImporterError("Parameter bank requires nonempty valid layer and field lists.")
        fields = []
        rows = []
        for key in keys:
            infos = []
            row = []
            for layer in layers:
                full_key = f"{self.model_prefix}layers.{layer}.{key}"
                try:
                    info = self.checkpoint.tensor_info(full_key)
                except KeyError as error:
                    raise ImporterError(f"Parameter bank is missing {full_key!r}.") from error
                infos.append(info)
                row.append(full_key)
            first = infos[0]
            if any(info.shape != first.shape or info.dtype != first.dtype for info in infos[1:]):
                raise ImporterError(f"Parameter bank field {key!r} changes shape or dtype across rows.")
            fields.append(BankField(key, tensor_type(first.dtype.value, first.shape), "checkpoint"))
            rows.append(tuple(row))
        # The schema is consumed by the importer and is part of the module's
        # semantic metadata; constructing it here never loads tensor payloads.
        return ParameterBankSchema(name, tuple(fields)), tuple(zip(*rows, strict=True))

    def import_module(self):
        from flagmega.compiler.importer.models.glm5_moe.graph import _Glm5MoeGraph

        c = self.config
        importer = self
        metadata = {
            "architecture": "Glm5NextForConditionalGeneration",
            "model_type": "glm5_next_text",
            "scope": "text-decoder",
            "revision": self.revision,
            "model_prefix": self.model_prefix,
            "num_hidden_layers": c.num_hidden_layers,
            "source_num_hidden_layers": c.num_hidden_layers,
            "mhc": c.mhc,
            "hc_mult": c.hc_mult,
            "hc_sinkhorn_iters": c.hc_sinkhorn_iters,
            "imported_layer_indices": importer.layers,
            "layer_types": c.layer_types,
            "mlp_layer_types": c.mlp_layer_types,
            "hidden_size": c.hidden_size,
            "vocab_size": c.vocab_size,
            "num_experts": c.num_experts,
            "num_experts_per_tok": c.num_experts_per_tok,
            "routed_scaling_factor": c.routed_scaling_factor,
            "swiglu_limit": c.swiglu_limit,
            "numerical_contract": "nncase",
            "mla_layer_indices": importer.mla_layers,
            "kda_layer_indices": importer.kda_layers,
            "dsa_indexer_types": c.indexer_types,
            "dsa_full_indexer_layers": importer.full_indexer_layers,
            "dsa_index_topk": c.index_topk,
            "dsa_index_kpool": c.index_kpool,
            "dsa_index_output_width": (c.index_topk + c.index_kpool - 1
                                        if c.indexer_types and c.index_kpool_always_select_tail else c.index_topk),
            "kda_num_heads": c.kda_num_heads,
            "kda_head_dim": c.kda_head_dim,
            "kda_conv_kernel_size": c.kda_conv_kernel_size,
        }

        graph = _Glm5MoeGraph(self, metadata=metadata).build()
        return verify_module(attach_import_source_locations(
            graph, architecture=metadata["architecture"], revision=self.revision))


__all__ = ["Glm5MoeImporter", "Glm5MoeModelImporter"]
