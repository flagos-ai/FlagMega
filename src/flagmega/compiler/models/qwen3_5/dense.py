# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense Qwen3.5 text decode with native packed GGUF projection weights."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from flagmega.compiler.core.importer.blocks.norm import wide_rms_norm
from flagmega.compiler.core.importer.core.checkpoint import checkpoint_from_path
from flagmega.compiler.core.importer.core.model_metadata import DENSE_GDN_MODEL_TYPE
from flagmega.compiler.core.importer.core.ragged import DEFAULT_RAGGED_BATCH, RaggedBatch
from flagmega.compiler.core.importer.core.source import attach_import_source_locations
from flagmega.compiler.models.qwen3_5.common import Qwen35Layer0Importer, Qwen35LayerConfig, _positive_int
from flagmega.compiler.models.qwen3_5.dense_graph import _Qwen35DenseGraph
from flagmega.errors import ImporterError
from flagmega.ir import verify_module
from flagmega.ir.schemas.decode_geometry import has_ordinary_decode_geometry
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig


def rms_norm(value, weight, epsilon, *, name, zero_bias=None):
    return wide_rms_norm(value, weight, epsilon, name=name, zero_bias=zero_bias)


@dataclass(frozen=True)
class Qwen35DenseConfig(Qwen35LayerConfig):
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    layer_types: tuple[str, ...]

    @property
    def query_size(self):
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self):
        return self.num_key_value_heads * self.head_dim

    @classmethod
    def parse(cls, source):
        base = Qwen35Layer0Importer._parse_config(source, allow_unquantized=True)
        text = source.get('text_config', source)
        heads = _positive_int(text, 'num_attention_heads')
        kv_heads = _positive_int(text, 'num_key_value_heads')
        dim = _positive_int(text, 'head_dim')
        rope = text.get('rope_parameters', {})
        fraction = float(rope.get('partial_rotary_factor', text.get('partial_rotary_factor', 0.25)))
        theta = float(rope.get('rope_theta', text.get('rope_theta', 10000000.0)))
        rotary = dim * fraction
        kinds = tuple(text['layer_types'])
        if len(kinds) != base.num_hidden_layers or any(k not in ('linear_attention', 'full_attention') for k in kinds):
            raise ImporterError('Dense Qwen3.5 layer_types must describe every decoder layer.')
        if heads % kv_heads or not 0 < rotary <= dim or not rotary.is_integer() or int(rotary) % 2:
            raise ImporterError('Invalid dense Qwen3.5 attention heads or rotary dimension.')
        if not math.isfinite(theta) or theta <= 0 or not math.isfinite(base.epsilon) or base.epsilon <= 0:
            raise ImporterError('Dense Qwen3.5 RoPE theta and RMSNorm epsilon must be finite and positive.')
        if text.get('attention_bias', False) or text.get('hidden_act', 'silu') != 'silu':
            raise ImporterError('Dense Qwen3.5 requires bias-free projections and SiLU.')
        return cls(**vars(base), num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=dim,
                   rotary_dim=int(rotary), rope_theta=theta, layer_types=kinds)

    def weight_shapes(self, kind):
        h, i = self.hidden_size, self.intermediate_size
        result = {
            'input_layernorm.weight': (h, ), 'post_attention_layernorm.weight': (h, ), 'mlp.gate_proj.weight': (i, h),
            'mlp.up_proj.weight': (i, h), 'mlp.down_proj.weight': (h, i)
        }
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
            result.update({
                'self_attn.q_proj.weight': (2 * self.query_size, h), 'self_attn.k_proj.weight': (self.kv_size, h),
                'self_attn.v_proj.weight': (self.kv_size, h), 'self_attn.q_norm.weight': (self.head_dim, ),
                'self_attn.k_norm.weight': (self.head_dim, ), 'self_attn.o_proj.weight': (h, self.query_size)
            })
        return result


class Qwen35DenseImporter:

    def __init__(self, checkpoint, *, revision=None, layers=None, block_size=256, num_blocks=16,
                 batch: RaggedBatch = DEFAULT_RAGGED_BATCH, _fixed_tokens=None,
                 _mtp=False, _mtp_kv_sync=False, _mtp_hidden_lanes=1, _expose_hidden=False,
                 _expose_gdn_trace=False, _gdn_out_of_place=False):
        self.checkpoint = checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        self.config = Qwen35DenseConfig.parse(self.checkpoint.config)
        quant = self.checkpoint.config.get("quantization_config", {})
        if quant.get("quant_method") not in (None, "gguf"):
            raise ImporterError("Complete dense Qwen3.5 supports BF16 and native GGUF weights.")
        self.revision = revision
        self.batch = batch if _fixed_tokens is None else None
        self.tokens = batch.tokens if self.batch is not None else _fixed_tokens
        self.token_leading = self.tokens if self.batch is None else -1
        self.block_size = block_size
        self.num_blocks = num_blocks
        c = self.config
        self.mtp = _mtp
        self.mtp_kv_sync = _mtp and _mtp_kv_sync
        self.mtp_hidden_lanes = _mtp_hidden_lanes
        self.expose_hidden = _expose_hidden and not _mtp
        self.expose_gdn_trace = _expose_gdn_trace
        self.gdn_out_of_place = _gdn_out_of_place
        if (_expose_gdn_trace or _gdn_out_of_place) and (
            _mtp or self.batch is not None or self.tokens not in range(2, 7)
        ):
            raise ImporterError(
                "GDN traces and separate state banks require a target verifier with 2 to 6 fixed token rows."
            )
        if self.mtp_kv_sync and (self.batch is not None or self.tokens not in range(1, 7)):
            raise ImporterError('MTP KV synchronization requires 1 to 6 fixed token rows.')
        if type(_mtp_hidden_lanes) is not int or _mtp_hidden_lanes not in (1, 8) or c.hidden_size % _mtp_hidden_lanes:
            raise ImporterError('MTP hidden input lanes must be one or eight and divide hidden_size.')
        if _mtp:
            if self.checkpoint.config.get('gguf', {}).get('architecture') != 'qwen35':
                raise ImporterError('MTP currently requires qwen35 GGUF.')
            if self.checkpoint.config.get('gguf', {}).get('nextn_predict_layers') != 1:
                raise ImporterError('Qwen3.5 MTP requires exactly one nextn prediction layer.')
            self.config = c = replace(c, layer_types=(*c.layer_types, 'full_attention'))
            layers = (c.num_hidden_layers,)
        self.layers = tuple(range(c.num_hidden_layers)) if layers is None else tuple(layers)
        if not self.layers or len(set(self.layers)) != len(self.layers) or any(
                type(i) is not int or not 0 <= i < c.num_hidden_layers + int(_mtp) for i in self.layers):
            raise ImporterError('Dense Qwen3.5 requested layer indices are invalid.')
        prefixes = [p for p in ('model.language_model.', 'model.') if p + 'embed_tokens.weight' in self.checkpoint.keys]
        if len(prefixes) != 1:
            raise ImporterError('Dense Qwen3.5 checkpoint requires an unambiguous embedding namespace.')
        self.model_prefix = prefixes[0]
        counts = Counter(c.layer_types[i] for i in self.layers)
        recurrent = {} if self.batch is None else self.batch.recurrent_options
        paged = {} if self.batch is None else self.batch.paged_options
        self.gdn_config = GatedDeltaNetStateConfig(max(1,
                                                       counts['linear_attention']), c.num_key_heads, c.num_value_heads,
                                                   c.key_head_dim, c.value_head_dim, c.conv_kernel_size, c.hidden_size,
                                                   **recurrent)
        self.paged_config = PagedAttentionStateConfig(max(1, counts['full_attention']), c.num_key_value_heads,
                                                      c.head_dim, block_size=block_size, num_blocks=num_blocks, **paged)

    def info(self, key, shape):
        info = self.checkpoint.tensor_info(key)
        if info.shape != shape:
            raise ImporterError(f'Tensor {key!r} requires shape {shape}, got {info.shape}.')
        if info.quant_type not in (None, 'IQ4_XS', 'Q4_K', 'Q4_0', 'Q8_0'):
            raise ImporterError(f'Unsupported GGUF encoding {info.quant_type!r} for {key!r}.')
        return info

    def import_module(self):
        c = self.config
        tokens, leading = self.tokens, self.token_leading
        metadata = {
            'architecture': 'Qwen3_5ForConditionalGeneration', 'model_type': DENSE_GDN_MODEL_TYPE,
            'scope': 'text-decoder', 'revision': self.revision,
            'model_prefix': self.model_prefix, 'num_hidden_layers': len(self.layers), 'source_num_hidden_layers':
            c.num_hidden_layers, 'imported_layer_indices': self.layers, 'layer_types': tuple(c.layer_types[i]
                                                                                             for i in self.layers),
            'hidden_size': c.hidden_size, 'vocab_size': c.vocab_size, 'numerical_contract': 'nncase'
        }
        if self.gdn_out_of_place:
            metadata['gdn_out_of_place'] = True
        if self.mtp:
            metadata.update(scope='mtp-draft',
                            numerical_contract='nncase', hidden_output='post-shared-head-norm',
                            hidden_input_lanes=self.mtp_hidden_lanes)
        if self.mtp_kv_sync:
            metadata.update(hidden_output='rotary-key', mtp_kv_only=True)
        if self.expose_hidden:
            metadata.update(hidden_output='post-final-norm')
        if self.expose_gdn_trace:
            metadata.update(gdn_trace='qkv-projection-input')
        if self.batch is not None:
            metadata["shape_bucket"] = self.batch.declaration()
        graph = _Qwen35DenseGraph(self, tokens, leading, metadata=metadata).build()
        if (self.batch is not None and not self.mtp
                and self.checkpoint.config.get("gguf", {}).get("nextn_predict_layers") == 1):
            draft = Qwen35DenseImporter(
                self.checkpoint, revision=self.revision, block_size=self.block_size, num_blocks=self.num_blocks,
                batch=self.batch, _mtp=True,
            ).import_module()
            graph = _attach_mtp_entry(graph, draft)
        return verify_module(
            attach_import_source_locations(graph, architecture=metadata['architecture'], revision=self.revision))


def _attach_mtp_entry(module, draft):
    """Add the NextN graph while retaining one node per shared weight."""
    shared = {(node.attrs["key"], node.type): node.id for node in module.nodes if node.op == "builtin.weight"}
    names = {function.name: ("mtp_draft" if function.name == draft.entry else "mtp_" + function.name)
             for function in draft.functions}
    ids = {}
    nodes = list(module.nodes)
    for node in draft.nodes:
        key = (node.attrs.get("key"), node.type)
        if node.op == "builtin.weight" and key in shared:
            ids[node.id] = shared[key]
            continue
        attrs = node.attrs if node.op != "builtin.call" else {**node.attrs, "callee": names[node.attrs["callee"]]}
        metadata = node.metadata
        if "function_parameter" in metadata:
            metadata = {**metadata, "function_parameter": names[metadata["function_parameter"]]}
        ids[node.id] = "mtp_" + node.id
        nodes.append(replace(node, id=ids[node.id], inputs=tuple(ids[value] for value in node.inputs),
                             attrs=attrs, metadata=metadata))
    functions = tuple(replace(
        function, name=names[function.name], parameters=tuple(ids[value] for value in function.parameters),
        outputs=tuple(ids[value] for value in function.outputs),
    ) for function in draft.functions)
    return replace(module, nodes=tuple(nodes), functions=(*module.functions, *functions),
                   metadata={**module.metadata, "model_entries": (module.entry, "mtp_draft")})


def supports_sm120_ordinary_decode(metadata):
    """Compatibility helper for ordinary decode geometry checks."""
    return has_ordinary_decode_geometry(metadata, token_counts=range(1, 7), hidden_multiple=256)
