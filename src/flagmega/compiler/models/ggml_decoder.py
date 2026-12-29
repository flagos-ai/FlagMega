# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Decoder parts of the GGUF models that run under ggml: Qwen3, Qwen3.5 (dense and MoE), MiniCPM5 MoE.

One importer call builds one program: a layer range of the model (``part``),
for one execution phase (``decode`` or a fixed ``prefill`` chunk) under one
numerics profile. Several programs share the GGUF's weights and one set of
states, which is how a model larger than one DSP address space is split.

A model of the same decoder family needs a config entry in
``InPlaceGGUFCheckpoint`` and, if its layers differ, a field of
``GgmlDecoderConfig``; ``docs/guides/hexagon.md`` describes the steps.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from flagmega.compiler.core.importer.blocks.norm import wide_rms_norm
from flagmega.compiler.core.importer.core.source import attach_import_source_locations
from flagmega.compiler.core.importer.gguf_in_place import InPlaceGGUFCheckpoint
from flagmega.compiler.core.importer.numerics.dense_decode import DenseDecodeNumerics, dense_decode_numerics
from flagmega.compiler.models.ggml_graph import _GgmlDecoderGraph
from flagmega.compiler.models.qwen3_5.common import Qwen35LayerConfig, _positive_int
from flagmega.errors import ImporterError
from flagmega.ir import verify_module
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig

NATIVE_ENCODINGS = (None, 'IQ4_XS', 'Q4_K', 'Q5_K', 'Q6_K', 'Q8_0')


_PURE_ATTENTION_MODELS = frozenset({'qwen3', 'minicpm5_moe'})


_MODEL_TYPES = _PURE_ATTENTION_MODELS | {'qwen3_5', 'qwen3_5_moe'}


def rms_norm(value, weight, epsilon, *, name, output_dtype='bfloat16', add_one=True):
    return wide_rms_norm(value, weight, epsilon, name=name, output_dtype=output_dtype, add_one=add_one)


@dataclass(frozen=True)
class GgmlDecoderConfig(Qwen35LayerConfig):
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    layer_types: tuple[str, ...]
    gated_attention: bool = True
    separate_attention_gate: bool = False
    qk_norm: bool = True
    # Mixture of experts (qwen35moe / minicpm5_moe; 0 experts: the dense MLP).
    leading_dense_block_count: int = 0
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    shared_expert_gated: bool = True
    router_scoring: str = 'softmax'
    router_bias: bool = False
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0

    def is_moe_layer(self, layer: int) -> bool:
        return self.num_experts > 0 and layer >= self.leading_dense_block_count

    @property
    def query_size(self):
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self):
        return self.num_key_value_heads * self.head_dim

    @classmethod
    def parse(cls, source):
        model_type = str(source.get('model_type', ''))
        if model_type not in _MODEL_TYPES:
            raise ImporterError(f'Unsupported ggml decoder model_type {model_type!r}; known: {sorted(_MODEL_TYPES)}.')
        text = source.get('text_config', source)
        is_minicpm5 = model_type == 'minicpm5_moe'
        pure_attention = model_type in _PURE_ATTENTION_MODELS
        layers = _positive_int(text, 'num_hidden_layers')
        kinds = tuple(text.get('layer_types') or (('full_attention', ) * layers if pure_attention else ()))
        if len(kinds) != layers or any(k not in ('linear_attention', 'full_attention') for k in kinds):
            raise ImporterError('The decoder layer_types must describe every decoder layer.')
        heads = _positive_int(text, 'num_attention_heads')
        kv_heads = _positive_int(text, 'num_key_value_heads')
        dim = _positive_int(text, 'head_dim')
        fraction = float(text.get('partial_rotary_factor', 1.0 if pure_attention else 0.25))
        theta = float(text.get('rope_theta', 10000000.0))
        epsilon = float(text.get('rms_norm_eps', 1e-6))
        rotary = dim * fraction
        if heads % kv_heads or not 0 < rotary <= dim or not rotary.is_integer() or int(rotary) % 2:
            raise ImporterError('Invalid decoder attention heads or rotary dimension.')
        if not math.isfinite(theta) or theta <= 0 or not math.isfinite(epsilon) or epsilon <= 0:
            raise ImporterError('The decoder RoPE theta and RMSNorm epsilon must be finite and positive.')
        if text.get('attention_bias', False) or text.get('hidden_act', 'silu') != 'silu':
            raise ImporterError('The decoder requires bias-free projections and SiLU.')

        # A model without recurrent layers still carries one (unused) GDN state slot.
        recurrent = {field: _positive_int(text, key) if key in text or not pure_attention else default
                     for field, key, default in (
                         ('num_key_heads', 'linear_num_key_heads', 1), ('num_value_heads', 'linear_num_value_heads', 1),
                         ('key_head_dim', 'linear_key_head_dim', 64), ('value_head_dim', 'linear_value_head_dim', 64),
                         ('conv_kernel_size', 'linear_conv_kernel_dim', 4))}
        if recurrent['num_value_heads'] % recurrent['num_key_heads'] or recurrent['conv_kernel_size'] < 2:
            raise ImporterError('Invalid decoder GDN head or convolution geometry.')
        padding = text.get('pad_token_id')
        experts = int(text.get('num_experts', 0) or 0)
        moe = {}
        if experts:
            moe = {
                'leading_dense_block_count': int(text.get('leading_dense_block_count', 0) or 0),
                'num_experts': experts,
                'num_experts_per_tok': _positive_int(text, 'num_experts_per_tok'),
                'moe_intermediate_size': _positive_int(text, 'moe_intermediate_size'),
                'shared_expert_intermediate_size': _positive_int(text, 'shared_expert_intermediate_size'),
                'shared_expert_gated': bool(text.get('shared_expert_gated', not is_minicpm5)),
                'router_scoring': str(text.get('router_scoring', 'sigmoid' if is_minicpm5 else 'softmax')),
                'router_bias': bool(text.get('router_bias', is_minicpm5)),
                'norm_topk_prob': bool(text.get('norm_topk_prob', True)),
                'routed_scaling_factor': float(text.get('routed_scaling_factor', 1.0)),
            }
            if moe['num_experts_per_tok'] > experts:
                raise ImporterError('MoE num_experts_per_tok exceeds num_experts.')
        return cls(vocab_size=_positive_int(text, 'vocab_size'), num_hidden_layers=layers,
                   hidden_size=_positive_int(text, 'hidden_size'),
                   intermediate_size=_positive_int(text, 'intermediate_size'), **recurrent, epsilon=epsilon,
                   weight_block_n=128, weight_block_k=128, padding_idx=None if padding is None else int(padding),
                   num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=dim,
                   rotary_dim=int(rotary), rope_theta=theta, layer_types=kinds,
                   gated_attention=bool(text.get('gated_attention', model_type != 'qwen3')),
                   separate_attention_gate=bool(text.get('separate_attention_gate', is_minicpm5)),
                   qk_norm=bool(text.get('qk_norm', not is_minicpm5)), **moe)

    def weight_shapes(self, kind, *, is_moe=None):
        h, i = self.hidden_size, self.intermediate_size
        use_moe = (self.num_experts > 0) if is_moe is None else bool(is_moe)
        result = {
            'input_layernorm.weight': (h, ), 'post_attention_layernorm.weight': (h, ), 'mlp.gate_proj.weight': (i, h),
            'mlp.up_proj.weight': (i, h), 'mlp.down_proj.weight': (h, i)
        }
        if use_moe:
            e, f, fs = self.num_experts, self.moe_intermediate_size, self.shared_expert_intermediate_size
            for key in ('mlp.gate_proj.weight', 'mlp.up_proj.weight', 'mlp.down_proj.weight'):
                del result[key]
            result.update({
                'mlp.gate.weight': (e, h), 'mlp.experts.gate_proj': (e, f, h), 'mlp.experts.up_proj': (e, f, h),
                'mlp.experts.down_proj': (e, h, f), 'mlp.shared_expert.gate_proj.weight': (fs, h),
                'mlp.shared_expert.up_proj.weight': (fs, h), 'mlp.shared_expert.down_proj.weight': (h, fs),
            })
            if self.shared_expert_gated:
                result['mlp.shared_expert_gate.weight'] = (h, )
            if self.router_bias:
                result['mlp.gate.e_score_correction_bias'] = (e, )
        if kind == 'linear_attention':
            result.update({
                'linear_attn.in_proj_qkv.weight': (self.conv_dim, h), 'linear_attn.in_proj_z.weight':
                (self.value_dim, h), 'linear_attn.in_proj_b.weight': (self.num_value_heads,
                                                                      h), 'linear_attn.in_proj_a.weight':
                (self.num_value_heads, h), 'linear_attn.conv1d.weight': (self.conv_dim, 1, self.conv_kernel_size),
                'linear_attn.A_log': (self.num_value_heads, ), 'linear_attn.dt_bias': (self.num_value_heads, ),
                'linear_attn.norm.weight': (self.value_head_dim, ), 'linear_attn.out_proj.weight': (h, self.value_dim)
            })
        else:
            if self.gated_attention and self.separate_attention_gate:
                result.update({
                    'self_attn.q_proj.weight': (self.query_size, h),
                    'self_attn.gate_proj.weight': (self.query_size, h),
                })
            else:
                q_out = (2 * self.query_size) if self.gated_attention else self.query_size
                result['self_attn.q_proj.weight'] = (q_out, h)
            result.update({
                'self_attn.k_proj.weight': (self.kv_size, h),
                'self_attn.v_proj.weight': (self.kv_size, h),
                'self_attn.o_proj.weight': (h, self.query_size),
            })
            if self.qk_norm:
                result['self_attn.q_norm.weight'] = (self.head_dim, )
                result['self_attn.k_norm.weight'] = (self.head_dim, )
        return result


class GgmlDecoderImporter:
    """``checkpoint``: a GGUF path or an ``InPlaceGGUFCheckpoint``. ``layers``: the layer indices of this part.
    ``num_tokens``: tokens per call. ``last_logits``: a prefill program computes the logits of one selected row."""

    def __init__(self, checkpoint, *, revision=None, layers=None, block_size=256, num_blocks=16, numerics=None,
                 part=None, num_tokens=1, last_logits=False, host_embedding=False):
        if part not in (None, 'prefix', 'middle', 'suffix'):
            raise ImporterError("The decoder part must be None, 'prefix', 'middle' or 'suffix'.")
        if last_logits and part not in (None, 'suffix'):
            raise ImporterError('last_logits applies to a module that ends in logits.')
        if type(num_tokens) is not int or num_tokens <= 0:
            raise ImporterError('The decoder num_tokens must be a positive integer.')
        self.part = part
        self.checkpoint = InPlaceGGUFCheckpoint(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        if self.checkpoint.config.get('quantization_config', {}).get('quant_method') != 'gguf':
            raise ImporterError('The ggml decoder importer requires a GGUF checkpoint.')
        self.numerics = numerics if isinstance(numerics, DenseDecodeNumerics) else dense_decode_numerics(numerics)
        self.config = c = GgmlDecoderConfig.parse(self.checkpoint.config)
        self.revision = revision
        self.num_tokens = num_tokens
        self.last_logits = bool(last_logits)
        self.host_embedding = bool(host_embedding)
        self.layers = tuple(range(c.num_hidden_layers)) if layers is None else tuple(layers)
        if (not self.layers and part not in ('prefix', 'suffix')) or len(set(self.layers)) != len(self.layers) or any(
                type(i) is not int or not 0 <= i < c.num_hidden_layers for i in self.layers):
            raise ImporterError('The requested decoder layer indices are invalid.')
        prefixes = [p for p in ('model.language_model.', 'model.') if p + 'embed_tokens.weight' in self.checkpoint.keys]
        if len(prefixes) != 1:
            raise ImporterError('The decoder checkpoint requires an unambiguous embedding namespace.')
        self.model_prefix = prefixes[0]
        counts = Counter(c.layer_types[i] for i in self.layers)
        self.gdn_config = GatedDeltaNetStateConfig(
            max(1, counts['linear_attention']), c.num_key_heads, c.num_value_heads, c.key_head_dim, c.value_head_dim,
            c.conv_kernel_size, c.hidden_size, activation_dtype=self.numerics.convolution_state)
        self.paged_config = PagedAttentionStateConfig(
            max(1, counts['full_attention']), c.num_key_value_heads, c.head_dim, block_size=block_size,
            num_blocks=num_blocks, cache_dtype=self.numerics.kv_cache)

    def info(self, key, shape):
        info = self.checkpoint.tensor_info(key)
        if info.shape != shape:
            raise ImporterError(f'Tensor {key!r} requires shape {shape}, got {info.shape}.')
        if info.quant_type not in NATIVE_ENCODINGS:
            raise ImporterError(f'Unsupported GGUF encoding {info.quant_type!r} for {key!r}.')
        return info

    def import_module(self):
        c = self.config
        tokens = self.num_tokens
        metadata = {
            'architecture': 'Qwen3_5ForConditionalGeneration', 'model_type': 'qwen3_5',
            'tokens_per_call': tokens,
            'scope': 'text-decoder', 'revision': self.revision,
            'model_prefix': self.model_prefix, 'num_hidden_layers': len(self.layers), 'source_num_hidden_layers':
            c.num_hidden_layers, 'imported_layer_indices': self.layers, 'layer_types': tuple(c.layer_types[i]
                                                                                             for i in self.layers),
            'hidden_size': c.hidden_size, 'vocab_size': c.vocab_size, 'numerical_contract': 'nncase'
        }
        if self.numerics.name != 'flagmega-bf16':
            metadata['numerics_profile'] = self.numerics.name
        if self.part is not None:
            metadata['model_part'] = self.part
        if self.host_embedding and self.part in (None, 'prefix'):
            span = self.checkpoint.tensor_byte_range(self.model_prefix + 'embed_tokens.weight')
            metadata['host_embedding'] = {
                'gguf_path': str(span.path),
                'quant_type': span.quant_type or 'F32',
                'data_offset': int(span.offset),
                'vocab_size': c.vocab_size,
                'hidden_size': c.hidden_size,
            }
        graph = _GgmlDecoderGraph(self, dialect='high_level', stage='imported', entry='main', metadata=metadata).build()
        return verify_module(
            attach_import_source_locations(graph, architecture=metadata['architecture'], revision=self.revision))


def is_in_place_gguf(source) -> bool:
    return bool(getattr(source, 'references_sources', False)) and isinstance(source.config.get('gguf'), Mapping)


def import_ggml_decoder_layer(source, layer: int, revision: str | None):
    return GgmlDecoderImporter(source, layers=(layer,), revision=revision or 'ggml-gguf').import_module()


def import_ggml_decoder_model(source, revision: str | None):
    return GgmlDecoderImporter(source, revision=revision or 'ggml-gguf').import_module()


def register_importers(registry) -> None:
    from flagmega.compiler.core.importer.core.registry import ModelImporterSpec

    registry.register(ModelImporterSpec(
        'minicpm5_moe',
        frozenset({'MiniCPM5MoEForCausalLM'}),
        frozenset({'minicpm5_moe'}),
        lambda source, layer, revision, **options: import_ggml_decoder_layer(source, layer, revision),
        lambda source, revision, **options: import_ggml_decoder_model(source, revision),
    ))
