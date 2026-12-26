# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint projection formats and model quantization profiles."""

from __future__ import annotations

import os
from math import prod

from flagmega.errors import ImporterError
from flagmega.importer.models.qwen4_moe.decoder import (
    INT8_BLOCK_K,
)
from flagmega.importer.models.qwen4_moe.modelopt import (
    expert_ranges,
    ranked_resident_experts,
)
from flagmega.importer.models.qwen4_moe.profiles import (
    _DENSE_Q6_K_PROJECTIONS,
    _HYBRID_BA_GROUP,
    _HYBRID_BF16_PROJECTIONS,
    _HYBRID_Q6_K_PROJECTIONS,
    _HYBRID_Q6K_DECODE_RESERVE_MIB,
    _HYBRID_QKV_GROUP,
    _INT8_ATTENTION_GROUPS,
    _INT8_HC_GROUPS,
    _INT8_QKVZBA_GROUP,
    _INT8_SHARED_GROUP,
    NVFP4_DENSE_POLICIES,
    _pack_projection,
)
from flagmega.importer.models.qwen4_moe.w4a16 import check_banks
from flagmega.ir import DType, tensor_type
from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout, nvfp4_bank
from flagmega.ir.ops.tensors.transform_weight_storage import nvfp4_weight_types, q6_k_weight_type


class _ProjectionPolicy:
    """Checkpoint projection formats and model quantization profiles."""

    def _configure_modelopt_profile(self, c, layer, use_hc_pre):
        if layer is not None:
            raise ImporterError("Qwen4 ModelOpt expert bank requires a full-model import.")
        self._configure_dense_packing(c, use_hc_pre)
        if self.hybrid_q6k_q8 and not self.int8_fp32_streams:
            raise ImporterError("The hybrid Q6_K/Q8 profile requires the packed INT8 FP32 streams profile.")
        self.pack_dense_q6_k = (
            self.hybrid_q6k_q8 or os.environ.get("FLAGMEGA_QWEN4_PACK_DENSE_Q6_K") == "1"
        )
        if self.pack_dense_q6_k and not self.int8_fp32_streams:
            raise ImporterError("Dense Q6_K requires the packed INT8 FP32 streams profile.")
        self.expert_bank = self.modelopt_expert_bank()
    def _configure_execution_profile(self, c):
        if self.w4a16:
            check_banks(self.checkpoint, self.model_prefix, self.layers, self.ple_layers)
            if self.kv_quant:
                raise ImporterError("W4A16 requires BF16 KV.")
        elif self.enable_prefill:
            if (self.expert_bank is None and not self.gguf) or self.use_hc_pre:
                raise ImporterError(
                    "Qwen4 prefill requires native GGUF or ModelOpt NVFP4 experts and primitive HC import."
                )
            if self.host_token_embedding is None and not self.gguf:
                self.host_token_embedding = {
                    "key": self.model_prefix + "embed_tokens.weight", "padding_idx": c.padding_idx,
                    "width": c.hidden_size,
                }
        if self.num_tokens > 1 and (
            not self.gguf or self.expert_bank is not None or self.use_hc_pre or self.enable_prefill
        ):
            raise ImporterError("Qwen4 fixed multi-token steps need a packed GGUF or ONNX checkpoint.")
        if self.gguf and not self.w4a16 and os.environ.get("FLAGMEGA_QWEN4_GGUF_HOST_TOKEN_EMBEDDING") == "1":
            self.host_token_embedding = {
                "key": self.model_prefix + "embed_tokens.weight", "padding_idx": c.padding_idx,
                "width": c.hidden_size,
            }

    def _configure_dense_packing(self, c, use_hc_pre):
        self.pack_nvfp4 = os.environ.get("FLAGMEGA_QWEN4_PACK_DENSE_NVFP4") == "1"
        if self.pack_nvfp4:
            self.nvfp4_dense_policy = os.environ.get("FLAGMEGA_QWEN4_NVFP4_DENSE_POLICY", "outputs")
            if self.nvfp4_dense_policy not in NVFP4_DENSE_POLICIES:
                raise ImporterError(f"FLAGMEGA_QWEN4_NVFP4_DENSE_POLICY must be one of {NVFP4_DENSE_POLICIES}.")
            self.lm_head_encoding = os.environ.get("FLAGMEGA_QWEN4_LM_HEAD_ENCODING", "INT8")
            if self.lm_head_encoding not in {"INT8", "NVFP4", "Q6_K"}:
                raise ImporterError("FLAGMEGA_QWEN4_LM_HEAD_ENCODING must be INT8, NVFP4, or Q6_K.")
        self.pack_dense = self.pack_nvfp4 or os.environ.get("FLAGMEGA_QWEN4_PACK_DENSE_INT8") == "1"
        if self.pack_dense:
            self.fuse_int8_projections = (not self.pack_nvfp4
                                         and os.environ.get("FLAGMEGA_QWEN4_FUSE_INT8_PROJECTIONS") == "1")
            self.int8_scale_dtype = os.environ.get("FLAGMEGA_QWEN4_INT8_SCALE_DTYPE", "float32")
            if self.int8_scale_dtype not in {"float32", "float16"}:
                raise ImporterError("FLAGMEGA_QWEN4_INT8_SCALE_DTYPE must be float32 or float16.")
            self.int8_fp32_streams = (
                not self.pack_nvfp4 and os.environ.get("FLAGMEGA_QWEN4_INT8_FP32_STREAMS") == "1"
            )
            if self.int8_fp32_streams:
                self.activation_dtype = DType.FLOAT32
                self.int8_scale_dtype = "float16"
            if use_hc_pre:
                raise ImporterError("Packed Qwen4 projections require primitive HC lowering.")
            key = self.model_prefix + "embed_tokens.weight"
            info = self.checkpoint.tensor_info(key)
            source = self.checkpoint.tensor_byte_range(key)
            shape = (c.vocab_size, c.hidden_size)
            if (info.dtype != DType.BFLOAT16 or info.shape != shape or source is None
                    or source.nbytes != prod(shape) * DType.BFLOAT16.itemsize):
                raise ImporterError(f"Host token embedding requires a contiguous BF16 checkpoint tensor {key!r}.")
            self.host_token_embedding = {"key": key, "padding_idx": c.padding_idx, "width": c.hidden_size}

    def nvfp4_projection(self, name, value_type):
        if not self.pack_nvfp4:
            return False
        n, k = (dim.fixed_value for dim in value_type.shape)
        if k % 32 or n * k < 262144:
            return False
        if name == "lm_head.weight":
            return self.lm_head_encoding == "NVFP4"
        policy = self.nvfp4_dense_policy
        if policy == "all" or name.startswith("mlp.shared_expert."):
            return True
        if name.startswith(("linear_attn.", "self_attn.")):
            return policy != "outputs" or name in {"linear_attn.out_proj.weight", "self_attn.o_proj.weight"}
        if policy in {"attention_hc", "attention_hc_all"} and name.endswith(
                (".input_mix_weight_down.weight", ".block_inject_weight.weight")):
            return True
        return policy == "attention_hc_all" and name.endswith(".input_mix_weight_up.weight")

    def pack_projection(self, name, value_type):
        return (self.pack_dense and (not self.hybrid_q6k_q8 or name not in _HYBRID_BF16_PROJECTIONS)
                and _pack_projection(name, value_type, int8_only=not self.pack_nvfp4))

    def q6_k_projection(self, name):
        if self.hybrid_q6k_q8:
            return name in _HYBRID_Q6_K_PROJECTIONS
        return ((self.pack_dense_q6_k and name in _DENSE_Q6_K_PROJECTIONS)
                or (name == "lm_head.weight" and self.lm_head_encoding == "Q6_K"))

    def projection_storage(self, name, value_type):
        if self.q6_k_projection(name):
            return (q6_k_weight_type(value_type),)
        if self.nvfp4_projection(name, value_type):
            return nvfp4_weight_types(value_type)
        n, k = (dim.fixed_value for dim in value_type.shape)
        block_k = 32 if self.hybrid_q6k_q8 else INT8_BLOCK_K
        return tensor_type("uint8", (n, k)), tensor_type(self.int8_scale_dtype, (n, -(-k // block_k)))

    def int8_projection_groups(self, kind):
        if self.hybrid_q6k_q8:
            attention = _INT8_ATTENTION_GROUPS[kind] if kind == "linear_attention" else _HYBRID_QKV_GROUP
            gates = (_HYBRID_BA_GROUP,) if kind == "linear_attention" else ()
            return (attention, *gates, _INT8_SHARED_GROUP, *_INT8_HC_GROUPS)
        if self.int8_fp32_streams:
            attention = _INT8_QKVZBA_GROUP if kind == "linear_attention" else _INT8_ATTENTION_GROUPS[kind]
            return (attention, _INT8_SHARED_GROUP, *_INT8_HC_GROUPS)
        return (_INT8_ATTENTION_GROUPS[kind], _INT8_SHARED_GROUP) if self.fuse_int8_projections else ()

    def modelopt_expert_bank(self):
        c = self.config
        geometry = dict(num_layers=c.num_hidden_layers, num_experts=c.num_experts,
                        top_k=c.num_experts_per_tok, hidden_dim=c.hidden_size, intermediate_dim=c.intermediate_size)
        layout = NVFP4ExpertLayout(**geometry, resident_count=0)
        keys = frozenset(self.checkpoint.keys)
        for layer in self.layers:
            for expert in range(c.num_experts):
                expert_ranges(self.checkpoint, self.model_prefix, layer, expert, layout.projection_shapes, keys)
        dense_types = [(name, weight) for layer in self.layers
                       for name, weight in c.weight_types(c.layer_types[layer]).items()
                       if not name.startswith("mlp.experts.")]
        dense_types.extend((name, weight) for _ in self.ple_layers for name, weight in c.ple_types().items())
        dense_types.extend(c.hc_types("hyper_connection_mixer", inject=False).items())
        head_type = tensor_type("bfloat16", (c.vocab_size, c.hidden_size))
        dense_types.append(("lm_head.weight", head_type))
        if not self.host_token_embedding and not c.tie_word_embeddings:
            dense_types.append(("embed_tokens.weight", head_type))
        storage_types = [storage_type for name, weight in dense_types
                         for storage_type in (self.projection_storage(name, weight)
                                              if self.pack_projection(name, weight)
                                              else (weight,))]
        dense_bytes = sum(weight.dtype.itemsize * prod(dim.fixed_value for dim in weight.shape)
                          for weight in storage_types)
        try:
            budget_mib = int(os.environ.get("FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB", "12288"))
            if budget_mib <= 0:
                raise ValueError
        except ValueError as error:
            raise ImporterError("FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB must be a positive integer.") from error
        reserve_mib = _HYBRID_Q6K_DECODE_RESERVE_MIB if self.hybrid_q6k_q8 else 0
        available = max(0, ((budget_mib - reserve_mib) << 20) - dense_bytes - layout.top_k * layout.slot_bytes)
        count = min(layout.num_layers * layout.num_experts, available // layout.slot_bytes)
        profile = os.environ.get("FLAGMEGA_QWEN4_EXPERT_PROFILE")
        if profile:
            packed_count_text = os.environ.get("FLAGMEGA_QWEN4_PACKED_EXPERT_COUNT")
            packed_count = count
            if packed_count_text is not None:
                try:
                    packed_count = int(packed_count_text)
                    if not 0 < packed_count <= count:
                        raise ValueError
                except ValueError as error:
                    raise ImporterError("Packed expert count must fit within the weight budget.") from error
            resident_ids = ranked_resident_experts(profile, layout.num_layers, layout.num_experts, packed_count)
            if packed_count < count:
                full = ranked_resident_experts(profile, layout.num_layers, layout.num_experts, count)
                self.extra_resident_experts = tuple(
                    tuple(sorted(set(desired).difference(packed)))
                    for packed, desired in zip(resident_ids, full, strict=True)
                )
            bank = nvfp4_bank(NVFP4ExpertLayout(**geometry, resident_count=None, resident_ids=resident_ids))
            expected_layout = os.environ.get("FLAGMEGA_QWEN4_PACKED_EXPERT_LAYOUT_SHA256")
            if expected_layout is not None and expected_layout != bank.manifest_sha256:
                raise ImporterError("Expert snapshot placement differs from the requested ranked layout.")
            return bank
        return nvfp4_bank(NVFP4ExpertLayout(**geometry, resident_count=count // layout.num_layers))

    def gguf_layer_types(self, kind, prefix):
        c = self.config
        types = c.weight_types(kind)
        del types["mlp.experts.gate_up_proj"]
        for part in ("gate", "up"):
            types[f"mlp.experts.{part}_proj"] = tensor_type(
                "bfloat16", (c.num_experts, c.intermediate_size, c.hidden_size))
        if kind == "full_attention":
            del types["self_attn.indexer.index_qk_proj.weight"]
            types["self_attn.indexer.q_proj.weight"] = tensor_type(
                "bfloat16", (c.indexer_n_heads * c.indexer_head_dim, c.hidden_size))
            types["self_attn.indexer.k_proj.weight"] = tensor_type("bfloat16", (c.indexer_head_dim, c.hidden_size))
        elif prefix + "linear_attn.in_proj_qkvz.weight" in self.checkpoint.keys:
            del types["linear_attn.in_proj_qkv.weight"], types["linear_attn.in_proj_z.weight"]
            types["linear_attn.in_proj_qkvz.weight"] = tensor_type(
                "bfloat16", (c.conv_dim + c.value_dim, c.hidden_size),
            )
        for block in ("attn", "mlp"):
            stem = f"{block}_hyper_connection."
            combined = stem + "input_mix_weight_down_inject.weight"
            if prefix + combined in self.checkpoint.keys:
                del types[stem + "input_mix_weight_down.weight"], types[stem + "block_inject_weight.weight"]
                types[combined] = tensor_type("bfloat16", (c.hc_lowrank + c.hc_count, c.hc_width))
        shexp_gate = "mlp.shared_expert_gate.weight"
        if (
            prefix + shexp_gate in self.checkpoint.keys
            and self.checkpoint.tensor_info(prefix + shexp_gate).shape == (c.hidden_size,)
        ):
            types[shexp_gate] = tensor_type("float32", (c.hidden_size,))
        return types

    def _numerical_contract(self):
        if self.w4a16:
            return "qwen4-gguf-w4a16-g32"
        return "qwen4-gguf-decode" if self.gguf else "qwen4-bf16-decode"
    def _describe_expert_overlap(self, metadata):
        metadata.update(sm120_nvfp4_overlap_gather=True, sm120_nvfp4_overlap_hits=True,
                        decode_only_metadata=("sm120_nvfp4_overlap_gather", "sm120_nvfp4_overlap_hits"))
        if (slots := os.environ.get("FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS")) is not None:
            try:
                slots = int(slots)
                if not 0 <= slots <= 256:
                    raise ValueError
                if self.dflash_verify and slots > 128:
                    raise ImporterError("DFlash2 verification supports at most 128 dynamic expert slots.")
            except ValueError as error:
                raise ImporterError("FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS must be between 0 and 256.") from error
            metadata["nvfp4_dynamic_slots"] = slots
            profile = os.environ.get("FLAGMEGA_QWEN4_EXPERT_PROFILE")
            if slots and profile and self.expert_bank is not None:
                layout = self.expert_bank.nvfp4
                total = sum(len(layout.resident_experts(layer)) for layer in range(layout.num_layers))
                total += sum(map(len, self.extra_resident_experts or ()))
                ranked = ranked_resident_experts(profile, layout.num_layers, layout.num_experts, total,
                                                 preserve_rank=True)
                metadata["nvfp4_cache_victims"] = tuple(tuple(reversed(layer[-slots:])) for layer in ranked)

    def _describe_expert_bank(self, metadata):
        if self.expert_bank is not None:
            metadata.update(expert_bank=self.expert_bank.to_data(), numerical_contract="qwen4-modelopt-nvfp4-decode")
            if not self.host_token_embedding:
                metadata["untiled_gdn_convolution"] = True
        if self.extra_resident_experts:
            metadata["nvfp4_extra_resident_experts"] = self.extra_resident_experts
