# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B (llama.cpp qwen4exp) text decode-1 and N-token prefill from GGUF.

Mirrors the Qwen3.5 MoE GGUF importer's reusable-decoder structure, adding the
hyper-connection (HC) stream wrapper, per-layer embeddings (PLE) and the Qwen4
GDN/attention numerics (sigmoid output gate, tiled value heads, add QK-norm,
direct GGUF RMSNorm gammas).  The example includes a NumPy reference for the dense attention boundary.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

from flagmega.errors import ImporterError
from flagmega.importer.blocks.norm import wide_rms_norm
from flagmega.importer.core.checkpoint import GGUFCheckpoint, checkpoint_from_path
from flagmega.importer.core.source import attach_import_source_locations
from flagmega.importer.models.qwen4.gguf_config import Qwen4GgufConfig as Qwen4GgufConfig
from flagmega.importer.models.qwen4.gguf_config import qwen4_gguf_config as qwen4_gguf_config
from flagmega.importer.models.qwen4.gguf_graph import _Graph
from flagmega.ir import DType, verify_module
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.ir.schemas.states.ple import PleStateConfig

NATIVE_ENCODINGS = ("IQ4_XS", "Q4_K", "Q4_0", "Q4_1", "Q5_0", "Q6_K", "Q8_0")


def rms_norm(value, weight, epsilon, *, name):
    """This checkpoint's gamma is a direct multiplier."""
    return wide_rms_norm(value, weight, epsilon, name=name, add_one=False)


class Qwen4GgufImporter:
    """Import text inference only; vision and MTP stay out of scope.

    The paged KV capacity (block_size x num_blocks) is hard-capped by the checkpoint's
    indexer_top_k QSA budget: the compiled attention is dense over the KV cache, so a
    larger capacity would silently run dense attention where the model selects only the
    indexer's top-k keys.
    """

    def __init__(self, checkpoint, *, layer=None, revision=None, block_size=256, num_blocks=16,
                 fused_shared_expert=True, packed_experts=True, execution_phase="decode", num_tokens=1,
                 all_logits=False, ple_table_input=False, fused_hc_norm=False):
        if execution_phase not in ("decode", "prefill"):
            raise ImporterError("Qwen4 execution_phase must be decode or prefill; it is not inferred from state.")
        if type(num_tokens) is not int or num_tokens <= 0 or execution_phase == "decode" and num_tokens != 1:
            raise ImporterError("Token count must be a positive integer; decode requires exactly one token.")
        if layer is not None:
            raise ImporterError("Qwen4 imports the full model only; HC/PLE depend on the complete stream.")
        self.execution_phase = execution_phase
        self.num_tokens = num_tokens
        if all_logits and execution_phase != "prefill":
            raise ImporterError("all_logits applies to prefill programs.")
        self.all_logits = bool(all_logits)
        # ple_table_input: the 10.7 GiB n-gram table stays in the GGUF file (on NVMe) instead of the rdata
        # pool. The host gathers the call's rows (tokens x heads raw table rows) into the `ple_table_rows`
        # input and passes `ple_rows` as each row's index into that input (0..tokens*heads-1), so the
        # program's gather and decode of a row are unchanged and results stay bitwise those of the
        # rdata-resident table.
        self.ple_table_input = bool(ple_table_input)
        # fused_hc_norm (model+chip opt-in, default off): the hyper-connection escapee
        # chains collapse into single kernels -- hc_norm becomes one norm_apply whose
        # (hc, e) gamma is an end-aligned broadcast scale, and hc_combine's sigmoid ->
        # doubling -> broadcast-materialization -> multiply chain becomes one
        # nn.hc_gate_scale. Only the qwen4 importer emits these forms, and only builds
        # that pass the flag enable them.
        self.fused_hc_norm = bool(fused_hc_norm)
        self.checkpoint = checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        self.fused_shared_expert = bool(fused_shared_expert)
        self.packed_experts = bool(packed_experts)
        source = (qwen4_gguf_config(self.checkpoint) if isinstance(self.checkpoint, GGUFCheckpoint)
                  else self.checkpoint.config)
        quant = source.get("quantization_config", {})
        if quant.get("quant_method") != "gguf":
            raise ImporterError("Native Qwen4 decode requires a GGUF checkpoint.")
        self.config = Qwen4GgufConfig.parse(source)
        self.revision = revision
        c = self.config
        self.layers = tuple(range(c.num_hidden_layers))
        counts = Counter(c.layer_types[i] for i in self.layers)
        self.gdn_config = GatedDeltaNetStateConfig(max(1, counts['linear_attention']), c.num_key_heads,
                                                   c.num_value_heads, c.key_head_dim, c.gdn_value_head_dim,
                                                   c.conv_kernel_size, c.hidden_size)
        capacity = block_size * num_blocks
        if num_tokens > capacity:
            raise ImporterError(
                f"Qwen4 fixed token count {num_tokens} exceeds the KV cache capacity of {capacity} tokens."
            )
        if c.indexer_top_k is not None and capacity > c.indexer_top_k:
            raise ImporterError(f"Qwen4 KV capacity {capacity} (block_size x num_blocks) exceeds "
                                f"indexer_top_k={c.indexer_top_k}: the compiled attention is dense over the paged "
                                "KV cache, so a capacity beyond the QSA indexer budget would silently run dense "
                                "attention where the model selects only the top-k keys. Reduce block_size or "
                                "num_blocks to fit the budget.")
        self.paged_config = PagedAttentionStateConfig(max(1, counts['full_attention']), c.num_key_value_heads,
                                                      c.head_dim, block_size=block_size, num_blocks=num_blocks)
        self.ple_config = PleStateConfig(max(1, len(c.ple_layers)), c.ple_channels, c.ple_history)

    # ---- weight contracts -------------------------------------------------
    def weight_shapes(self, kind):
        c = self.config
        h, e, i, shared = c.hidden_size, c.num_experts, c.intermediate_size, c.shared_intermediate_size
        hc, rank = c.hyper_connections, c.hyper_connection_rank
        result = {
            'hc_attn_norm.weight': (hc * h, ), 'hc_attn_down_inject.weight': (rank + hc, hc * h),
            'hc_attn_up.weight': (hc * h, rank), 'hc_ffn_norm.weight': (hc * h, ),
            'hc_ffn_down_inject.weight': (rank + hc, hc * h), 'hc_ffn_up.weight': (hc * h, rank),
            'ffn_gate_inp.weight': (e, h), 'ffn_gate_exps.weight': (e, i, h),
            'ffn_up_exps.weight': (e, i, h), 'ffn_down_exps.weight': (e, h, i),
            'ffn_gate_shexp.weight': (shared, h), 'ffn_up_shexp.weight': (shared, h),
            'ffn_down_shexp.weight': (h, shared), 'ffn_gate_inp_shexp.weight': (h, ),
        }
        if kind == 'linear_attention':
            result.update({
                'attn_qkv_gate.weight': (c.conv_dim + c.value_dim, h),
                'ssm_beta_alpha.weight': (2 * c.num_value_heads, h),
                'ssm_conv1d.weight': (c.conv_dim, c.conv_kernel_size),
                'ssm_dt.bias': (c.num_value_heads, ), 'ssm_a': (c.num_value_heads, ),
                'ssm_norm.weight': (c.key_head_dim, ), 'ssm_out.weight': (h, c.value_dim),
            })
        else:
            result.update({
                'attn_q.weight': (2 * c.query_size, h), 'attn_k.weight': (c.kv_size, h),
                'attn_v.weight': (c.kv_size, h), 'attn_q_norm.weight': (c.head_dim, ),
                'attn_k_norm.weight': (c.head_dim, ), 'attn_output.weight': (h, c.query_size),
            })
        return result

    def ple_weight_shapes(self):
        c = self.config
        h, hc = c.hidden_size, c.hyper_connections
        return {
            'ple_key.weight': (hc * h, h), 'ple_value.weight': (h, h),
            'ple_norm_key.weight': (hc * h, ), 'ple_norm_query.weight': (hc * h, ),
            'ple_norm_conv.weight': (hc * h, ), 'ple_conv1d.weight': (hc * h, c.ple_conv_kernel),
        }

    def info(self, key, shape):
        info = self.checkpoint.tensor_info(key)
        if info.shape != tuple(shape):
            raise ImporterError(f'Tensor {key!r} requires shape {tuple(shape)}, got {info.shape}.')
        if info.quant_type not in (None, *NATIVE_ENCODINGS):
            raise ImporterError(f'Unsupported GGUF encoding {info.quant_type!r} for {key!r}.')
        return info

    def _shared_gate_info(self, infos):
        """The F32 [h] sigmoid-gate vector imported as a BF16 [1, h] row."""
        key = 'ffn_gate_inp_shexp.weight'
        info = infos[key]
        if info.quant_type is not None:
            raise ImporterError('Qwen4 GGUF shared expert gate must stay unquantized.')
        return {**infos, key: replace(info, dtype=DType.BFLOAT16, shape=(1, self.config.hidden_size),
                                      data_offsets=None, physical_shape=None)}

    EXPERT_KEYS = ('ffn_gate_exps.weight', 'ffn_up_exps.weight', 'ffn_down_exps.weight')
    PACKED_EXPERT_KEY = 'ffn_experts_packed'

    def _packed_expert_infos(self, infos):
        from flagmega.ir.ops.nn.moe.quantized_moe_decode import packed_expert_layout
        c = self.config
        gate, up, down = (infos[key] for key in self.EXPERT_KEYS)
        shared = tuple(infos['ffn_' + part + '_shexp.weight'].quant_type for part in ('gate', 'up', 'down'))
        if (not self.packed_experts or not self.fused_shared_expert or None in shared or shared[0] != shared[1]
                or gate.quant_type is None or gate.quant_type != up.quant_type or down.quant_type is None):
            return infos
        *_, expert_bytes = packed_expert_layout(c.hidden_size, c.intermediate_size, gate.quant_type, down.quant_type)
        packed = replace(gate, key=self.PACKED_EXPERT_KEY, dtype=DType.UINT8, shape=(c.num_experts, expert_bytes),
                         data_offsets=None, quant_type=f'packed:{gate.quant_type}/{down.quant_type}',
                         physical_shape=(c.num_experts, expert_bytes))
        result = {key: info for key, info in infos.items() if key not in self.EXPERT_KEYS}
        result[self.PACKED_EXPERT_KEY] = packed
        return result

    def _split_rows(self, info, key, rows):
        """One contiguous row block of a packed projection, as a constant field."""
        width = info.shape[-1] if info.quant_type is None else info.physical_shape[-1]
        return replace(info, key=key, shape=(rows, self.config.hidden_size), data_offsets=None,
                       physical_shape=None if info.quant_type is None else (rows, width))

    def _split_qkv_gate_infos(self, infos):
        c = self.config
        info = infos['attn_qkv_gate.weight']
        result = {key: value for key, value in infos.items() if key != 'attn_qkv_gate.weight'}
        result['gdn_qkv.weight'] = self._split_rows(info, 'gdn_qkv.weight', c.conv_dim)
        result['gdn_z.weight'] = self._split_rows(info, 'gdn_z.weight', c.value_dim)
        return result

    def _split_beta_alpha_infos(self, infos):
        c = self.config
        info = infos['ssm_beta_alpha.weight']
        result = {key: value for key, value in infos.items() if key != 'ssm_beta_alpha.weight'}
        result['gdn_b.weight'] = self._split_rows(info, 'gdn_b.weight', c.num_value_heads)
        result['gdn_a.weight'] = self._split_rows(info, 'gdn_a.weight', c.num_value_heads)
        return result

    def _split_query_gate_infos(self, infos):
        c = self.config
        info = infos['attn_q.weight']
        result = {key: value for key, value in infos.items() if key != 'attn_q.weight'}
        result['attn_q_proj.weight'] = self._split_rows(info, 'attn_q_proj.weight', c.query_size)
        result['attn_gate_proj.weight'] = self._split_rows(info, 'attn_gate_proj.weight', c.query_size)
        return result

    def _conv1d_info(self, infos):
        info = infos['ssm_conv1d.weight']
        return {**infos, 'ssm_conv1d.weight': replace(info, shape=(self.config.conv_dim, 1,
                                                                   self.config.conv_kernel_size))}

    def _decoder_infos(self, kind, infos):
        infos = self._shared_gate_info(infos)
        infos = self._packed_expert_infos(infos)
        if kind == 'linear_attention':
            infos = self._split_qkv_gate_infos(infos)
            infos = self._split_beta_alpha_infos(infos)
            infos = self._conv1d_info(infos)
        else:
            infos = self._split_query_gate_infos(infos)
        return infos

    # ---- graph ------------------------------------------------------------
    def import_module(self):
        c = self.config
        hc = c.hyper_connections
        rank = c.hyper_connection_rank
        metadata = {
            'architecture': 'Qwen4ForConditionalGeneration', 'model_type': 'qwen4',
            'mode': 'decode-1' if self.execution_phase == 'decode' else 'prefill',
            'execution_phase': self.execution_phase, 'tokens_per_call': self.num_tokens, 'all_logits': self.all_logits,
            'ple_table': 'input' if self.ple_table_input else 'rdata',
            'scope': 'text-decoder', 'revision': self.revision, 'num_hidden_layers': len(self.layers),
            'source_num_hidden_layers': c.num_hidden_layers, 'imported_layer_indices': self.layers,
            'layer_types': tuple(c.layer_types[i] for i in self.layers), 'hidden_size': c.hidden_size,
            'vocab_size': c.vocab_size, 'num_experts': c.num_experts, 'num_experts_per_tok': c.num_experts_per_tok,
            'intermediate_size': c.intermediate_size, 'shared_intermediate_size': c.shared_intermediate_size,
            'hyper_connections': hc, 'hyper_connection_rank': rank, 'ple_layers': c.ple_layers,
            'numerical_contract': 'nncase',
        }
        graph = _Graph(self, dialect='high_level', stage='imported', entry='main', metadata=metadata).build()
        return verify_module(
            attach_import_source_locations(graph, architecture=metadata['architecture'], revision=self.revision))


__all__ = ["Qwen4GgufConfig", "Qwen4GgufImporter"]
