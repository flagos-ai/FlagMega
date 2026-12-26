# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 text inference import with independently owned decode state."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

from flagmega.errors import ImporterError
from flagmega.importer.core.checkpoint import checkpoint_from_path
from flagmega.importer.core.source import attach_import_source_locations
from flagmega.importer.models.qwen4_moe.config import Qwen4MoeConfig
from flagmega.importer.models.qwen4_moe.decoder import (
    PREFILL_MIN_TOKENS,
)
from flagmega.importer.models.qwen4_moe.graph import _Qwen4MoeGraph as _Qwen4MoeGraph
from flagmega.importer.models.qwen4_moe.modelopt import (
    quantized_layers,
    validate_quantization,
)
from flagmega.importer.models.qwen4_moe.ple_staging import build_ple_host_staging_metadata
from flagmega.importer.models.qwen4_moe.profiles import _HYBRID_Q6K_DECODE_RESERVE_MIB
from flagmega.importer.models.qwen4_moe.profiles import NUMERICAL_ACCEPTANCE as NUMERICAL_ACCEPTANCE
from flagmega.importer.models.qwen4_moe.profiles import NVFP4_DENSE_POLICIES as NVFP4_DENSE_POLICIES
from flagmega.importer.models.qwen4_moe.profiles import QWEN4_BUCKETS as QWEN4_BUCKETS
from flagmega.importer.models.qwen4_moe.projection_policy import _ProjectionPolicy
from flagmega.importer.models.qwen4_moe.speculation import _checkpoint_dflash_tap_layers
from flagmega.importer.models.qwen4_moe.speculation import _dflash_tap_layers as _dflash_tap_layers
from flagmega.ir import DimVar, DType, tensor_type, verify_module
from flagmega.ir.schemas.shape_bucket import SPECULATIVE_VERIFY_ROLE
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.ir.schemas.states.speculative_verify import (
    GDN_TRACE_LAYOUT,
    INDEX_TRACE_LAYOUT,
    MAX_SMALL_T,
    verify_trace_layout,
    with_verify_trace,
)


class Qwen4MoeImporter(_ProjectionPolicy):

    int8_scale_dtype = "float32"
    hybrid_q6k_q8 = False
    pack_dense_q6_k = False

    @staticmethod
    def _parse_longctx_options(buckets, num_blocks, block_size, modelopt, *, num_tokens):
        prefill_max_env = os.environ.get("FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS")
        dflash = os.environ.get("FLAGMEGA_QWEN4_DFLASH_VERIFY") == "1"
        prefill_max = int(prefill_max_env) if prefill_max_env is not None else (8192 if dflash else 2048)
        if prefill_max < 2:
            raise ImporterError("FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS must be at least 2.")
        if buckets is not None:
            ranges = tuple((low, high) for _, low, high in buckets)
            if len(ranges) != 2 or ranges[0] != (1, 1) or ranges[1][0] != 2 or ranges[1][1] < 2:
                raise ImporterError("Qwen4 dual-bucket import requires decode [1,1] and prefill [2,max].")
            prefill_max = ranges[1][1]
        max_context_env = os.environ.get("FLAGMEGA_QWEN4_MAX_CONTEXT")
        if max_context_env is not None:
            max_context = int(max_context_env)
            if max_context < 256:
                raise ImporterError("FLAGMEGA_QWEN4_MAX_CONTEXT must be at least 256.")
            num_blocks = max(num_blocks, (max_context + block_size - 1) // block_size)
        elif modelopt:
            num_blocks = max(num_blocks, (prefill_max + 64 + block_size - 1) // block_size)
        capacity = num_blocks * block_size
        if num_tokens > capacity:
            raise ImporterError(
                f"Qwen4 fixed token count {num_tokens} exceeds the KV cache capacity of {capacity} tokens."
            )
        kv_quant = os.environ.get("FLAGMEGA_QWEN4_KV_QUANT") or None
        if kv_quant not in {None, "int8_g64"}:
            raise ImporterError(f"Unsupported FLAGMEGA_QWEN4_KV_QUANT {kv_quant!r}.")
        return prefill_max, num_blocks, kv_quant


    def __init__(self, checkpoint, *, layer=None, revision=None, block_size=256, num_blocks=16, use_hc_pre=False,
                 enable_prefill=None, buckets=None, context_tokens=None, num_tokens=1, qsa_query_block=1,
                 cuda_graph_decode=True):
        if type(num_tokens) is not int or num_tokens <= 0:
            raise ImporterError("Qwen4 num_tokens must be a positive integer.")
        self.num_tokens = num_tokens
        if type(qsa_query_block) is not int or qsa_query_block <= 0 or num_tokens % qsa_query_block:
            raise ImporterError("Qwen4 qsa_query_block must be a positive divisor of num_tokens.")
        self.qsa_query_block = qsa_query_block
        self.dflash_tap_layers = ()
        if context_tokens is not None:
            if type(context_tokens) is not int or context_tokens <= 0 or context_tokens % block_size:
                raise ImporterError(f"Qwen4 context_tokens must be a positive multiple of {block_size}.")
            num_blocks = context_tokens // block_size
        if enable_prefill is not None and type(enable_prefill) is not bool:
            raise ImporterError("Qwen4 enable_prefill must be a boolean.")
        self.enable_prefill = (buckets is not None or os.environ.get("FLAGMEGA_QWEN4_ENABLE_PREFILL") == "1"
                               if enable_prefill is None else enable_prefill)
        self.dflash_verify = os.environ.get("FLAGMEGA_QWEN4_DFLASH_VERIFY") == "1"
        if self.dflash_verify:
            self.enable_prefill = True
        self.checkpoint = checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        self.gguf = self.checkpoint.config.get("gguf")
        self.gguf_q8_0_rne_f32 = self.gguf and os.environ.get("FLAGMEGA_QWEN4_GGUF_Q8_ACTIVATIONS") == "1"
        self.gguf_routed_bank = self.enable_prefill or os.environ.get("FLAGMEGA_QWEN4_GGUF_ROUTED_BANK") == "1"
        modelopt = not self.gguf and bool(quantized_layers(self.checkpoint))
        self.config = c = Qwen4MoeConfig.parse(self.checkpoint.config, modelopt=modelopt)
        if num_tokens > 1:
            self.dflash_tap_layers = _checkpoint_dflash_tap_layers(self.checkpoint)
        self.prefill_max_tokens, num_blocks, self.kv_quant = self._parse_longctx_options(
            buckets, num_blocks, block_size, modelopt, num_tokens=num_tokens,
        )
        self.tokens = DimVar("tokens", 1, self.prefill_max_tokens) if self.enable_prefill else num_tokens
        if layer is not None and (type(layer) is not int or not 0 <= layer < c.num_hidden_layers):
            raise ImporterError("Qwen4 requested layer is out of range.")
        self.layers = tuple(range(c.num_hidden_layers)) if layer is None else (layer,)
        self.dflash_taps = _dflash_tap_layers(self.layers) if self.dflash_verify else ()
        self.ple_layers = tuple(layer for layer in self.layers if layer + 1 in c.ple_layer_ids)
        if type(use_hc_pre) is not bool:
            raise ImporterError("Qwen4 use_hc_pre must be a boolean.")
        if use_hc_pre and self.gguf:
            raise ImporterError("Qwen4 packed GGUF HC uses native linear projections.")
        self.use_hc_pre = use_hc_pre
        self.revision = revision
        prefixes = [prefix for prefix in ("model.language_model.", "model.")
                    if prefix + "embed_tokens.weight" in self.checkpoint.keys]
        if len(prefixes) != 1:
            raise ImporterError("Qwen4 checkpoint must provide one unambiguous text prefix.")
        self.model_prefix = prefixes[0]
        self.w4a16 = bool(
            self.gguf and self.enable_prefill
            and self.checkpoint.tensor_info(
                self.model_prefix + f"layers.{self.layers[0]}.mlp.experts.gate_proj"
            ).quant_type == "Q4_0"
        )
        self.cuda_graph_decode = cuda_graph_decode and (not self.gguf or self.w4a16)
        self.activation_dtype = DType.FLOAT32 if self.gguf and not self.w4a16 else DType.BFLOAT16
        self.expert_bank = None
        self.extra_resident_experts = ()
        self.hybrid_q6k_q8 = os.environ.get("FLAGMEGA_QWEN4_HYBRID_Q6K_Q8") == "1"
        if self.hybrid_q6k_q8 and not modelopt:
            raise ImporterError("The hybrid Q6_K/Q8 profile requires a native ModelOpt NVFP4 checkpoint.")
        self.pack_q4_0x8 = bool(self.gguf) and os.environ.get(
            "FLAGMEGA_QWEN4_PACK_Q4_0X8", "1" if self.gguf.get("pack_q4_0x8") else "0") == "1"
        self.pack_dense = False
        self.pack_nvfp4 = False
        self.fuse_int8_projections = False
        self.int8_fp32_streams = False
        self.lm_head_encoding = "INT8"
        self.nvfp4_dense_policy = "all"
        self.host_token_embedding = None
        if modelopt and validate_quantization(self.checkpoint, c, self.model_prefix):
            self._configure_modelopt_profile(c, layer, use_hc_pre)
        self._configure_execution_profile(c)
        if self.dflash_verify and (
                not self.hybrid_q6k_q8 or (c.hidden_size, c.vocab_size) != (2048, 248320)
                or self.prefill_max_tokens <= MAX_SMALL_T + 1):
            raise ImporterError("DFlash2 verification requires the full hybrid Q6_K/Q8 target profile.")
        self.counts = counts = Counter(c.layer_types[layer] for layer in self.layers)
        self.gdn_config = GatedDeltaNetStateConfig(max(1, counts["linear_attention"]), c.num_key_heads,
                                                  c.num_value_heads, c.key_head_dim, c.value_head_dim,
                                                  c.conv_kernel_size, c.hidden_size,
                                                  activation_dtype=self.activation_dtype)
        self.gdn_updates_type = self.gdn_config.updates_type(max(1, num_tokens))
        self.kept_rows_type = tensor_type("int32", (PREFILL_MIN_TOKENS,))
        self.gate_padding_type = tensor_type("float32", (num_tokens, c.num_value_heads))
        kv_cache_dtype = (DType.UINT8 if self.kv_quant == "int8_g64"
                          else (DType.FLOAT16 if self.gguf and not self.w4a16 else DType.BFLOAT16))
        self.paged_config = PagedAttentionStateConfig(max(1, counts["full_attention"]), c.num_key_value_heads,
                                                      c.head_dim, block_size=block_size, num_blocks=num_blocks,
                                                      cache_dtype=kv_cache_dtype, kv_quant=self.kv_quant)
        self.index_config = PagedAttentionStateConfig(
            self.paged_config.num_layers, 1, c.indexer_head_dim,
            block_size=block_size, num_blocks=num_blocks,
            pooled_ratio=(c.indexer_compress_ratio if self.kv_quant == "int8_g64" else None),
        )
        self.gdn_ref_type = self.gdn_config.ref_type
        self.index_ref_type = self.index_config.ref_type
        if self.dflash_verify:
            if (counts["linear_attention"], counts["full_attention"], len(self.ple_layers), self.kv_quant
                    ) != (30, 10, 1, "int8_g64"):
                raise ImporterError("DFlash2 verification requires 30 recurrent layers, 10 pooled layers and one PLE.")
            self.gdn_ref_type = with_verify_trace(
                self.gdn_ref_type, verify_trace_layout(GDN_TRACE_LAYOUT, MAX_SMALL_T),
            )
            self.index_ref_type = with_verify_trace(
                self.index_ref_type, verify_trace_layout(INDEX_TRACE_LAYOUT, MAX_SMALL_T),
            )











    def _build_shape_bucket_metadata(self):
        if self.dflash_verify:
            first_prefill = MAX_SMALL_T + 1
            buckets_spec = [
                {"id": "small_t", "ranges": {"tokens": [1, MAX_SMALL_T]},
                 "execution_mode": "cuda_graph", "role": SPECULATIVE_VERIFY_ROLE},
            ]
        else:
            first_prefill = 2
            mode = "cuda_graph" if self.cuda_graph_decode else "eager_static"
            buckets_spec = [{"id": "decode", "ranges": {"tokens": [1, 1]}, "execution_mode": mode}]
        short_raw = os.environ.get("FLAGMEGA_QWEN4_PREFILL_SHORT_MAX")
        if short_raw is not None:
            try:
                short_max = int(short_raw)
                if not first_prefill <= short_max < self.prefill_max_tokens:
                    raise ValueError
            except ValueError as error:
                raise ImporterError(
                    "FLAGMEGA_QWEN4_PREFILL_SHORT_MAX must be an integer in "
                    f"[{first_prefill}, prefill_max_tokens)."
                ) from error
            buckets_spec.extend((
                {
                    "id": "prefill_short", "ranges": {"tokens": [first_prefill, short_max]},
                    "execution_mode": "eager_dynamic",
                },
                {
                    "id": "prefill",
                    "ranges": {"tokens": [short_max + 1, self.prefill_max_tokens]},
                    "execution_mode": "eager_dynamic",
                },
            ))
        else:
            buckets_spec.append({
                "id": "prefill", "ranges": {"tokens": [first_prefill, self.prefill_max_tokens]},
                "execution_mode": "eager_dynamic",
            })
        return {
            "schema": "flagmega.shape-bucket/v2", "enable": True,
            "variables": {"tokens": {"min": 1, "max": self.prefill_max_tokens}},
            "buckets": buckets_spec,
        }

    def import_module(self):
        c = self.config
        config_digest = getattr(self.checkpoint, "genai_config_sha256", None)

        metadata = {
            "architecture": "Qwen4MoeForConditionalGeneration",
            "model_type": "qwen4_moe",
            "scope": "text-decoder",
            "revision": self.revision,
            "model_prefix": self.model_prefix,
            "qwen4_decode_abi": 1,
            "tokens_per_call": self.num_tokens,
            "rollback_slots": self.num_tokens - 1 if self.num_tokens < PREFILL_MIN_TOKENS else 0,
            **({"prefill_kept_rows": PREFILL_MIN_TOKENS} if self.num_tokens >= PREFILL_MIN_TOKENS else {}),
            **({"dflash_tap_layers": self.dflash_tap_layers, "retain_speculative_taps": True}
               if self.dflash_tap_layers else {}),
            "checkpoint_path": (str(self.checkpoint.path) if self.gguf else
                                str(self.checkpoint.root) if hasattr(self.checkpoint, "root") else None),
            "num_hidden_layers": len(self.layers),
            "source_num_hidden_layers": c.num_hidden_layers,
            "imported_layer_indices": self.layers,
            "layer_types": tuple(c.layer_types[layer] for layer in self.layers),
            "ple_layer_ids": tuple(layer + 1 for layer in self.ple_layers),
            "hidden_size": c.hidden_size,
            "vocab_size": c.vocab_size,
            "num_experts": c.num_experts,
            "num_experts_per_tok": c.num_experts_per_tok,
            "numerical_contract": self._numerical_contract(),
            **({"checkpoint_provenance": {
                "format": "onnx-int4-gs32", "declared_revision": self.revision,
                "genai_config_sha256": config_digest,
            }} if config_digest is not None else {}),
        }
        if self.enable_prefill:
            metadata["shape_bucket"] = self._build_shape_bucket_metadata()
        if self.dflash_verify:
            metadata["dflash_tap_layers"] = self.dflash_taps
            metadata.update(speculative_state_abi=1, retain_speculative_taps=True)
            metadata["sm120_lazy_gdn_commit"] = True
            metadata["dflash_head_key"] = (
                self.model_prefix + "embed_tokens.weight" if c.tie_word_embeddings else "lm_head.weight"
            )
        self._describe_expert_bank(metadata)
        overlap_gather = self.dflash_verify or (
            self.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_OVERLAP_GATHER") == "1"
        )
        screen_head = self.dflash_verify or (
            self.int8_fp32_streams and (c.vocab_size, c.hidden_size) == (248320, 2048)
            and os.environ.get("FLAGMEGA_QWEN4_SCREEN_INT8_HEAD") == "1"
        )
        if screen_head:
            dp4a3 = self.dflash_verify or os.environ.get("FLAGMEGA_QWEN4_SCREEN_INT8_HEAD_DP4A3") == "1"
            metadata["int8_head_weight_layout"] = "int8_dp4a_3_3_2" if dp4a3 else "int8_hi4_mid2_lo2"
        if screen_head and os.environ.get("FLAGMEGA_QWEN4_SM120_DECODE_TUNING") == "1":
            metadata["sm120_decode_tuning"] = "seeded"
        if overlap_gather:
            self._describe_expert_overlap(metadata)
        if self.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_BF16_RESIDUALS") == "1":
            metadata["sm120_bf16_residual_rounding"] = True
        if (self.int8_fp32_streams and self.enable_prefill
                and os.environ.get("FLAGMEGA_QWEN4_PREFILL_BF16_STREAMS") == "1"):
            metadata["sm120_prefill_bf16_streams"] = True
        if self.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_INT8_REUSE_ROWS") == "1":
            metadata["sm120_int8_reuse_rows"] = True
        if self.host_token_embedding:
            metadata.update(host_token_embedding=self.host_token_embedding, batched=self.enable_prefill,
                            numerical_contract=("qwen4-modelopt-nvfp4-dense-decode" if self.pack_nvfp4
                                                else "qwen4-modelopt-nvfp4-int8-decode"))
            if self.gguf:
                metadata["numerical_contract"] = "qwen4-gguf-decode"
        if self.int8_fp32_streams:
            metadata["fp32_residual_fusions"] = True
        if self.hybrid_q6k_q8:
            metadata["host_table_storage"] = "q8_0"
            metadata["host_q8_decode_reserve_mib"] = _HYBRID_Q6K_DECODE_RESERVE_MIB
            if len(self.layers) == c.num_hidden_layers:
                metadata["numerical_acceptance"] = NUMERICAL_ACCEPTANCE
        if self.pack_dense_q6_k:
            metadata["dense_projection_encoding"] = "Q6_K"
        if self.ple_layers or self.host_token_embedding:
            metadata["host_staging_tables"] = build_ple_host_staging_metadata(
                self.checkpoint, c, self.model_prefix, metadata["ple_layer_ids"],
                token_embedding=self.host_token_embedding, batched=self.enable_prefill,
            )
        graph = _Qwen4MoeGraph(self, metadata=metadata).build()
        return verify_module(attach_import_source_locations(graph, architecture=metadata["architecture"],
                                                            revision=self.revision))
