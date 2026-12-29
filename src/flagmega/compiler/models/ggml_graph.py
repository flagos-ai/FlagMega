# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build dense decoder graphs over native GGML checkpoint storage."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from flagmega.compiler.core.importer.blocks.attention import apply_rotary, scalar_storage, vectorize_storage
from flagmega.compiler.core.importer.blocks.ffn import native_expert_mlp, scaled_gate_up, scaled_projection
from flagmega.compiler.core.importer.blocks.recurrent import gated_delta_net, gdn_convolution
from flagmega.ir import F, Module, TupleType, effect, tensor_type

if TYPE_CHECKING:
    from flagmega.compiler.models.ggml_decoder import GgmlDecoderImporter


class _GgmlDecoderGraph(Module):

    def __init__(self, importer: GgmlDecoderImporter, **kwargs):
        self.importer = importer
        self.c = importer.config
        self.numerics = importer.numerics
        self.tokens = importer.num_tokens
        self.quantization = (
            {} if self.numerics.activation_quantization is None else {
                'activation_quantization': self.numerics.activation_quantization
            }
        )
        self.add_one_norm = importer.checkpoint.config.get('model_type') not in ('qwen3', 'minicpm5_moe')
        super().__init__(**kwargs)

    def normalize(self, value, weight, name):
        from flagmega.compiler.models.ggml_decoder import rms_norm

        return rms_norm(
            value, weight, self.c.epsilon, name=name,
            output_dtype=self.numerics.normalized, add_one=self.add_one_norm,
        )

    def cast(self, value, dtype, name):
        if value.type.dtype.value == dtype:
            return value
        return F.tensors.cast(value, dtype, rounding_contract='preserve', name=name)

    def weight_at(self, key, shape, *, group=None, node_id=None):
        info = self.importer.info(key, shape)
        return self.weight(key, info.storage_type, key=key, source=info.source,
                           id=node_id or ('w_' + key.replace('.', '_')),
                           metadata={} if group is None else {'rdata_group': group})

    def project(self, value, weights, infos, key, *, name, output_dtype=None, activation_quantization=None):
        encoding = infos[key].quant_type
        output_dtype = output_dtype or self.numerics.projection_output
        if encoding is None:
            return F.math.matmul(value, weights[key], transpose_b=True, output_data_type=output_dtype,
                                 name=name)
        n, k = infos[key].shape
        scale = F.builtin.splat_const(tensor_type('float32', ((n + 127) // 128, (k + 127) // 128)), 1.0)
        act_q = {'activation_quantization': activation_quantization} if activation_quantization else self.quantization
        return scaled_projection(value, weights[key], scale, weight_block_n=128, weight_block_k=128,
                                          weight_encoding=encoding, output_data_type=output_dtype,
                                          **act_q, name=name)

    def linear_attention(self, value, state, layer_id, weights, infos, name):
        c = self.c

        def proj(key, x=value):
            return self.project(x, weights, infos, 'linear_attn.' + key + '.weight', name=name + '_' + key)

        view = F.nn.gated_delta_net_state_slice(state, layer_id, name=name + '_state_view')
        conv = gdn_convolution(
            proj('in_proj_qkv'), view, weights['linear_attn.conv1d.weight'],
            kernel_size=c.conv_kernel_size, name=name + '_convolution',
        )
        convolved, updated = F.tensors.get_items(conv, 0, 1, name_prefix=name + '_conv')
        encodings = {
            part + '_weight_encoding': infos['linear_attn.in_proj_' + part + '.weight'].quant_type
            for part in ('b', 'a')
            if infos['linear_attn.in_proj_' + part + '.weight'].quant_type is not None
        }
        if self.numerics.gate_quantization is not None and len(encodings) == 2:
            encodings['projection_activation_quantization'] = self.numerics.gate_quantization
        recurrent = gated_delta_net(
            updated, convolved, proj('in_proj_z'), value, weights['linear_attn.in_proj_b.weight'],
            weights['linear_attn.in_proj_a.weight'], weights['linear_attn.A_log'],
            weights['linear_attn.dt_bias'], weights['linear_attn.norm.weight'], num_key_heads=c.num_key_heads,
            num_value_heads=c.num_value_heads, key_head_dim=c.key_head_dim, value_head_dim=c.value_head_dim,
            epsilon=c.epsilon, value_head_order=self.importer.checkpoint.config.get('gguf', {}).get(
                'value_head_order', 'grouped'), **encodings, name=name + '_recurrent')
        return proj('out_proj', F.tensors.get_item(recurrent, 0)), state

    def full_attention(self, value, state, layer_id, advance, cosine, sine, weights, infos, name):
        c, tokens, numerics = self.c, self.tokens, self.numerics

        def proj(key):
            return self.project(value, weights, infos, 'self_attn.' + key + '_proj.weight', name=name + '_' + key)

        # Qwen stores [query, gate] rows interleaved per head. Split the
        # projected activations, leaving the original packed weights intact.
        if c.gated_attention and c.separate_attention_gate:
            query = F.tensors.reshape(proj('q'), (tokens, c.num_attention_heads, c.head_dim))
            gate = F.tensors.reshape(proj('gate'), (tokens, c.num_attention_heads, c.head_dim))
        elif c.gated_attention:
            qg = F.tensors.reshape(proj('q'), (tokens, c.num_attention_heads, 2, c.head_dim))
            query, gate = (F.tensors.reshape(F.tensors.slice(qg, starts=(i, ), ends=(i + 1, ), axes=(2, )),
                                             (tokens, c.num_attention_heads, c.head_dim)) for i in (0, 1))
        else:
            query = F.tensors.reshape(proj('q'), (tokens, c.num_attention_heads, c.head_dim))
            gate = None
        key, val = (F.tensors.reshape(proj(part), (tokens, c.num_key_value_heads, c.head_dim))
                    for part in ('k', 'v'))
        if c.qk_norm:
            query = self.normalize(query, weights['self_attn.q_norm.weight'], name + '_q_norm')
            key = self.normalize(key, weights['self_attn.k_norm.weight'], name + '_k_norm')
        query, key = (apply_rotary(x, cosine, sine, rotary_dim=c.rotary_dim, name=name + '_' + part + '_rope')
                      for part, x in (('q', query), ('k', key)))
        packed_q, packed_k, packed_v = (vectorize_storage(x, 8, axis=-1) for x in (query, key, val))
        no_advance = F.builtin.scalar_const(tensor_type('bool', ()), False)
        layout = ('seq', 'head', 'dim')
        state = F.nn.update_paged_attention_kv_cache(packed_k, state, layer_id, no_advance, cache_kind='key',
                                                     layout=layout)
        state = F.nn.update_paged_attention_kv_cache(packed_v, state, layer_id, advance, cache_kind='value',
                                                     layout=layout)
        rounding = {} if numerics.attention_probability == 'normalized' else {
            'probability_rounding': numerics.attention_probability,
            'softmax_block_size': numerics.attention_softmax_block}
        attended = F.nn.paged_attention(packed_q, state, layer_id, scale=c.head_dim**-0.5, layout=layout,
                                        hidden_size=c.query_size, **rounding)
        attended = scalar_storage(attended, axis=-1)
        if gate is not None:
            gate = F.math.sigmoid(gate)
            attended = F.math.mul(self.cast(attended, gate.type.dtype.value, name + '_attention_result'), gate)
        output = self.project(F.tensors.reshape(attended, (tokens, c.query_size)), weights, infos,
                              'self_attn.o_proj.weight', name=name + '_attention_output')
        return output, state

    def decoder(self, kind, infos, state_type, rotary_type, index, *, is_moe=False):
        c, tokens, numerics = self.c, self.tokens, self.numerics
        name = 'decode_' + ('linear' if kind == 'linear_attention' else 'attention') + '_' + str(index)
        params = []

        def parameter(key, value_type):
            node = self.input(key, value_type, id=name + '_' + key.replace('.', '_'),
                              metadata={'function_parameter': name})
            params.append(node)
            return node

        hidden = parameter('hidden', tensor_type(numerics.hidden, (tokens, c.hidden_size)))
        state = parameter('state', state_type)
        layer_id = parameter('layer_id', tensor_type('int32', ()))
        if kind == 'full_attention':
            advance = parameter('advance_sequence', tensor_type('bool', ()))
            cosine, sine = (parameter(k, rotary_type) for k in ('rotary_cos', 'rotary_sin'))
        weights = {key: parameter(key, info.storage_type) for key, info in infos.items()}
        normalized = self.normalize(hidden, weights['input_layernorm.weight'], name + '_input_norm')
        if kind == 'linear_attention':
            attention, updated = self.linear_attention(normalized, state, layer_id, weights, infos, name)
        else:
            attention, updated = self.full_attention(normalized, state, layer_id, advance, cosine, sine,
                                                     weights, infos, name)
        residual = F.math.add(hidden, self.cast(attention, numerics.hidden, name + '_attention_hidden'),
                              name=name + '_attention_residual')
        normalized = self.normalize(residual, weights['post_attention_layernorm.weight'], name + '_post_norm')
        gate_key, up_key = 'mlp.gate_proj.weight', 'mlp.up_proj.weight'
        if is_moe:
            gate_key, up_key = 'mlp.shared_expert.gate_proj.weight', 'mlp.shared_expert.up_proj.weight'
            scale = F.builtin.splat_const(tensor_type(
                'float32', ((c.shared_expert_intermediate_size + 127) // 128, (c.hidden_size + 127) // 128)
            ), 1.0)
            shared = scaled_gate_up(normalized, weights[gate_key], weights[up_key], scale, scale,
                                     activation='silu', weight_block_n=128, weight_block_k=128,
                                     gate_weight_encoding=infos[gate_key].quant_type,
                                     up_weight_encoding=infos[up_key].quant_type, **self.quantization,
                                     name=name + '_shared_gate_up')
            shared = self.project(shared, weights, infos, 'mlp.shared_expert.down_proj.weight',
                                  name=name + '_shared_down')
            mlp = native_expert_mlp(
                normalized, weights['mlp.gate.weight'], weights['mlp.experts.gate_proj'],
                weights["mlp.experts.up_proj"], weights["mlp.experts.down_proj"], shared=shared,
                shared_router=weights["mlp.shared_expert_gate.weight"] if c.shared_expert_gated else None,
                bias=weights["mlp.gate.e_score_correction_bias"] if c.router_bias else None,
                top_k=c.num_experts_per_tok,
                gate_encoding=infos['mlp.experts.gate_proj'].quant_type,
                up_encoding=infos['mlp.experts.up_proj'].quant_type,
                down_encoding=infos['mlp.experts.down_proj'].quant_type,

                normalize=c.norm_topk_prob,
                scoring=c.router_scoring,
                scaling=c.routed_scaling_factor,
                name=name + "_routed_experts")
        elif infos[gate_key].quant_type is not None and infos[up_key].quant_type is not None:
            scale = F.builtin.splat_const(
                tensor_type('float32', ((c.intermediate_size + 127) // 128, (c.hidden_size + 127) // 128)), 1.0)
            mlp = scaled_gate_up(normalized, weights[gate_key], weights[up_key], scale, scale,
                                  activation='silu', weight_block_n=128, weight_block_k=128,
                                  gate_weight_encoding=infos[gate_key].quant_type,
                                  up_weight_encoding=infos[up_key].quant_type, **self.quantization,
                                  name=name + '_mlp_gate_up')
        else:
            gate = self.project(normalized, weights, infos, gate_key, name=name + '_mlp_gate')
            up = self.project(normalized, weights, infos, up_key, name=name + '_mlp_up')
            mlp = F.math.mul(F.math.mul(gate, F.math.sigmoid(gate)), up)
        if not is_moe:
            mlp = self.project(mlp, weights, infos, 'mlp.down_proj.weight', name=name + '_mlp_down')
        output = F.math.add(residual, self.cast(mlp, numerics.hidden, name + '_mlp_hidden'), name=name + '_output')
        self.function(name, params, (output, updated),
                      attrs={'calling_convention': 'device', 'noinline': True, 'reusable': True})
        return name, tuple(infos)

    def forward(self):
        from flagmega.compiler.models.ggml_decoder import rms_norm

        importer, c, tokens, numerics = self.importer, self.c, self.tokens, self.numerics
        emb_key = importer.model_prefix + 'embed_tokens.weight'
        emb_info = importer.info(emb_key, (c.vocab_size, c.hidden_size))
        if importer.part in ('middle', 'suffix'):
            ids = hidden = self.input('hidden', tensor_type(numerics.hidden, (tokens, c.hidden_size)),
                                      id='hidden')
        elif importer.host_embedding:
            ids = hidden = self.input('input_embeds', tensor_type(numerics.hidden, (tokens, c.hidden_size)),
                                      id='input_embeds')
        else:
            ids = self.input('input_ids', tensor_type('int32', (tokens, )), id='input_ids')
        entry_gdn = gdn = self.input('gated_delta_net_state', importer.gdn_config.ref_type, id='gdn_state')
        entry_paged = paged = self.input('paged_attention_state', importer.paged_config.ref_type,
                                         id='paged_state')
        last_row = self.input('last_row', tensor_type('int32', (1, )), id='last_row') \
            if importer.last_logits and tokens > 1 else None
        if importer.part in (None, 'prefix') and not importer.host_embedding:
            embedding = self.weight_at(emb_key, emb_info.shape)
            attrs = {} if emb_info.quant_type is None else {'weight_encoding': emb_info.quant_type}
            if emb_info.quant_type is not None and numerics.hidden != 'bfloat16':
                attrs['output_data_type'] = numerics.hidden
            hidden = F.nn.embedding(ids, embedding, padding_idx=c.padding_idx, **attrs, name='token_embedding')
        positions = F.nn.rotary_embedding(hidden, paged, head_dim=c.rotary_dim, theta=c.rope_theta,
                                          name='position_embeddings')
        cosine, sine = F.tensors.get_items(positions, 0, 1, name_prefix='main_rotary')
        counts = Counter(c.layer_types[i] for i in importer.layers)
        indices, decoders = Counter(), {}
        for layer in importer.layers:
            kind = c.layer_types[layer]
            is_moe = c.is_moe_layer(layer)
            shapes = c.weight_shapes(kind, is_moe=is_moe)
            prefix = f'{importer.model_prefix}layers.{layer}.'
            infos = {key: importer.info(prefix + key, shape) for key, shape in shapes.items()}
            signature = (kind, is_moe,
                         tuple((key, str(info.storage_type), info.quant_type) for key, info in infos.items()))
            state = gdn if kind == 'linear_attention' else paged
            if signature not in decoders:
                decoders[signature] = self.decoder(
                    kind, infos, state.type, cosine.type, len(decoders), is_moe=is_moe
                )
            name, keys = decoders[signature]
            local_layer = indices[kind]
            indices[kind] += 1
            weights = {key: self.weight_at(prefix + key, shapes[key]) for key in keys}
            args = [hidden, state, F.builtin.scalar_const(tensor_type('int32', ()), local_layer)]
            if kind == 'full_attention':
                advance = F.builtin.scalar_const(tensor_type('bool', ()), indices[kind] == counts[kind])
                args.extend((advance, cosine, sine))
            args.extend(weights[key] for key in keys)
            call = F.builtin.call(
                *args, callee=name, result_type=TupleType((hidden.type, state.type)), effect=effect(
                    'read_write',
                    'gated_delta_net_state' if kind == 'linear_attention' else 'paged_attention_kv_cache'),
                name=f'layer_{layer}_call', metadata={'layer_index': layer, 'state_layer_index': local_layer})
            hidden, updated = F.tensors.get_items(call, 0, 1, name_prefix=f'layer_{layer}')
            if kind == 'linear_attention':
                gdn = updated
            else:
                paged = updated
        if importer.part in ('prefix', 'middle'):
            self.function('main', (ids, entry_gdn, entry_paged), (hidden, gdn, paged))
            return
        if importer.part == 'suffix':
            embedding = self.weight_at(emb_key, emb_info.shape)
        norm_key = importer.model_prefix + 'norm.weight'
        norm = self.weight_at(norm_key, (c.hidden_size, ))
        hidden = rms_norm(hidden, norm, c.epsilon, name='final_norm', output_dtype=numerics.normalized,
                          add_one=self.add_one_norm)
        if last_row is not None:
            hidden = F.nn.embedding(last_row, hidden, name='last_row_hidden')
        lm_key = ('lm_head.weight' if 'lm_head.weight' in importer.checkpoint.keys else
                  importer.model_prefix + 'embed_tokens.weight')
        lm_info = importer.info(lm_key, (c.vocab_size, c.hidden_size))
        if lm_key != emb_key:
            head = self.weight_at(lm_key, lm_info.shape)
        elif lm_info.quant_type is not None and numerics.head_quantization is not None:
            # Hexagon panel-repacks lm_head in place while embedding pins GGUF rows.
            head = self.weight_at(lm_key, lm_info.shape, node_id='w_lm_head_weight')
        else:
            head = embedding
        logits = self.project(hidden, {lm_key: head}, {lm_key: lm_info}, lm_key, name='logits',
                              output_dtype='float32', activation_quantization=numerics.head_quantization)
        token = F.nn.greedy_sample(logits, name='next_token')
        inputs = (ids, entry_gdn, entry_paged) + ((last_row, ) if last_row is not None else ())
        self.function('main', inputs, (logits, token, gdn, paged))
