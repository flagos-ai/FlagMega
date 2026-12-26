# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compose hybrid attention, experts, and residual streams for GGUF."""

from __future__ import annotations

from collections import Counter

from flagmega.errors import ImporterError
from flagmega.ir import F, Module, TupleType, effect, tensor_type


class _Graph(Module):
    def __init__(self, importer, **kwargs):
        super().__init__(**kwargs)
        self.importer = importer
        self.c = importer.config
        self.tokens = importer.num_tokens
        self.hc = self.c.hyper_connections
        self.e = self.c.hidden_size
        self.rank = self.c.hyper_connection_rank

    def weight_at(self, key, shape, *, group=None):
        importer = self.importer
        info = importer.info(key, shape)
        # GGUF stores negative ssm_a, so alias it to linear_attn.A_log for log(-a)
        # conversion before the GDN kernel restores the negative decay via -exp.
        parts = key.split('.')
        weight_key = (f'model.language_model.layers.{parts[1]}.linear_attn.A_log'
                      if len(parts) == 3 and parts[0] == 'blk' and parts[2] == 'ssm_a' and parts[1].isdigit()
                      else key)
        return self.weight(key, info.storage_type, key=weight_key, source=info.source,
                           id='w_' + key.replace('.', '_'),
                           metadata={} if group is None else {'rdata_group': group})

    def project(self, value, weights, infos, key, *, name, output_dtype=None):
        encoding = infos[key].quant_type
        if encoding is None:
            return F.math.matmul(value, weights[key], transpose_b=True, output_data_type=output_dtype,
                                 name=name)
        n, k = infos[key].shape
        scale = F.builtin.splat_const(tensor_type('float32', ((n + 127) // 128, (k + 127) // 128)), 1.0)
        return F.math.block_scaled_matmul(value, weights[key], scale, weight_block_n=128, weight_block_k=128,
                                          weight_encoding=encoding, output_data_type=output_dtype, name=name)

    def runtime_splat(self, target_type, scalar, *, name):
        # A scalar splat shaped like a runtime value would be frozen at token size (prefill 512x
        # decode), breaking the shared rdata pool. Freeze a unit splat once and broadcast at runtime.
        shape = tuple(d.fixed_value for d in target_type.shape)
        unit = tensor_type(target_type.dtype, (1, ) * len(shape))
        const = F.builtin.splat_const(unit, scalar, name=name + '_const')
        return F.tensors.broadcast_to(const, shape=shape, name=name + '_bcast',
                                      metadata={'runtime_only': True})

    def hc_norm(self, value, weight, *, name):
        """Per-stream RMSNorm over the last axis with a (hc, e) gamma."""
        importer, c, tokens, hc, e = self.importer, self.c, self.tokens, self.hc, self.e
        wide = F.tensors.cast(value, 'float32')
        stats = F.nn.norm_stats(wide, axis=-1, use_mean=False, name=name + '_stats')
        if importer.fused_hc_norm:
            # Gamma enters as a (hc, e) parameter end-aligned on the value shape: it
            # freezes in rdata at (hc, e) for every token count (decode and prefill
            # share one pool) and the broadcast runs inside the norm-apply kernel
            # instead of a materialized runtime copy. round_before_scale keeps the
            # bf16 rounding boundary of the norm -> mul -> cast chain, so values are
            # bit-for-bit unchanged.
            gamma = F.tensors.cast(F.tensors.reshape(weight, (hc, e)), 'float32')
            zero = F.builtin.splat_const(tensor_type('float32', (e, )), 0.0)
            return F.nn.norm_apply(value, stats, gamma, zero, axis=-1, epsilon=c.epsilon,
                                   use_mean=False, round_before_scale=True,
                                   output_dtype='bfloat16', wider_parameters=True,
                                   name=name + '_norm')
        ones = F.builtin.splat_const(tensor_type('float32', (e, )), 1.0)
        zero = F.builtin.splat_const(tensor_type('float32', (e, )), 0.0)
        normalized = F.nn.norm_apply(value, stats, ones, zero, axis=-1, epsilon=c.epsilon, use_mean=False,
                                     round_before_scale=False, output_dtype='float32', name=name + '_norm')
        gamma = F.tensors.cast(F.tensors.reshape(weight, (hc, e)), 'float32')
        # runtime_only: freeze gamma once at (hc, e) and broadcast at runtime, so the rdata image
        # is token-count independent and decode/prefill share one pool in the ggml-flagos provider.
        gamma = F.tensors.broadcast_to(gamma, shape=(tokens, hc, e), name=name + '_gamma',
                                       metadata={'runtime_only': True})
        scaled = F.math.mul(normalized, gamma, name=name + '_scaled')
        return F.tensors.cast(scaled, 'bfloat16', name=name + '_bf16')

    def hc_mix(self, streams, norm_w, weights, infos, down_key, up_key, *, with_inject, name):
        tokens, hc, e, rank = self.tokens, self.hc, self.e, self.rank
        xn = self.hc_norm(streams, norm_w, name=name + '_norm')
        flat = F.tensors.reshape(xn, (tokens, hc * e), name=name + '_flat')
        li = self.project(flat, weights, infos, down_key, name=name + '_down')
        li = F.math.mul(li, self.runtime_splat(li.type, 1.0 / hc, name=name + '_down_scale'),
                        name=name + '_down_scale')
        if with_inject:
            lo = F.tensors.slice(li, starts=(0, ), ends=(rank, ), axes=(1, ), name=name + '_lo')
            inject = F.tensors.slice(li, starts=(rank, ), ends=(rank + hc, ), axes=(1, ), name=name + '_inject')
        else:
            lo, inject = li, None
        gate = self.project(F.math.silu(lo, name=name + '_silu'), weights, infos, up_key, name=name + '_up')
        gate = F.tensors.reshape(gate, (tokens, hc, e), name=name + '_gate_rows')
        mixed = F.math.mul(xn, F.math.sigmoid(gate, name=name + '_sigmoid'), name=name + '_gated')
        mixed = F.math.reduce_sum(mixed, axes=(1, ), keep_dims=False, name=name + '_sum')
        mixed = F.math.mul(mixed, self.runtime_splat(mixed.type, 1.0 / hc, name=name + '_scale'),
                           name=name + '_scale')
        return mixed, inject

    def hc_combine(self, streams, value, inject, *, name):
        importer, tokens, hc, e = self.importer, self.tokens, self.hc, self.e
        if importer.fused_hc_norm and inject is not None:
            # One kernel reads the (tokens, hc) inject and (tokens, e) value and
            # broadcasts in-kernel: sigmoid -> doubling -> gated outer product.
            # It reproduces the sigmoid/doubling/broadcast-materialization/
            # multiply chain bit for bit (three bf16 rounding boundaries).
            scaled = F.nn.hc_gate_scale(inject, value, gate_multiplier=2.0,
                                        name=name + '_scaled')
            return F.math.add(streams, scaled, name=name + '_combine')
        value_b = F.tensors.broadcast_to(F.tensors.reshape(value, (tokens, 1, e)), shape=(tokens, hc, e),
                                         name=name + '_value')
        if inject is None:
            return F.math.add(streams, value_b, name=name + '_combine')
        signal = F.math.mul(F.math.sigmoid(inject, name=name + '_sigmoid'),
                            self.runtime_splat(inject.type, 2.0, name=name + '_double'), name=name + '_double')
        signal_b = F.tensors.broadcast_to(F.tensors.reshape(signal, (tokens, hc, 1)), shape=(tokens, hc, e),
                                          name=name + '_inject')
        return F.math.add(streams, F.math.mul(signal_b, value_b, name=name + '_scaled'), name=name + '_combine')

    def ple_module(self, streams, ple_emb, state_view, weights, infos, *, name):
        c, tokens, hc, e = self.c, self.tokens, self.hc, self.e
        key_proj = self.project(ple_emb, weights, infos, 'ple_key.weight', name=name + '_key')
        key = self.hc_norm(F.tensors.reshape(key_proj, (tokens, hc, e)), weights['ple_norm_key.weight'],
                           name=name + '_key_norm')
        query = self.hc_norm(streams, weights['ple_norm_query.weight'], name=name + '_query_norm')
        dot = F.math.reduce_sum(F.math.mul(key, query, name=name + '_dot'), axes=(-1, ), keep_dims=False,
                                name=name + '_sum')
        dot = F.math.mul(dot, self.runtime_splat(dot.type, e ** -0.5, name=name + '_scale'),
                         name=name + '_scale')
        gate = F.nn.ple_gate_arm(dot, floor_epsilon=1e-6, name=name + '_gate')
        value = self.project(ple_emb, weights, infos, 'ple_value.weight', name=name + '_value')
        value_b = F.tensors.broadcast_to(F.tensors.reshape(value, (tokens, 1, e)), shape=(tokens, hc, e),
                                         name=name + '_value_b')
        gate_b = F.tensors.broadcast_to(F.tensors.reshape(gate, (tokens, hc, 1)), shape=(tokens, hc, e),
                                        name=name + '_gate_b')
        gated = F.math.mul(value_b, gate_b, name=name + '_gated')
        normalized = self.hc_norm(gated, weights['ple_norm_conv.weight'], name=name + '_conv_norm')
        flat = F.tensors.reshape(normalized, (tokens, hc * e), name=name + '_flat')
        conv_w = F.tensors.cast(F.tensors.reshape(weights['ple_conv1d.weight'], (hc * e, 1, c.ple_conv_kernel)),
                                'float32', name=name + '_conv_weight')
        conv = F.nn.ple_convolution(flat, state_view, conv_w, conv_kernel_size=c.ple_conv_kernel,
                                    dilation=c.ple_ngram_size, name=name + '_conv')
        convolved, updated = F.tensors.get_items(conv, 0, 1, name_prefix=name + '_conv_out')
        convolved = F.tensors.reshape(convolved, (tokens, hc, e), name=name + '_conv_rows')
        residual = F.math.add(streams, gated, name=name + '_residual')
        return F.math.add(residual, convolved, name=name + '_out'), updated

    def linear_attention(self, value, state, layer_id, weights, infos, name):
        c = self.c
        view = F.nn.gated_delta_net_state_slice(state, layer_id, name=name + '_state_view')
        qkv = self.project(value, weights, infos, 'gdn_qkv.weight', name=name + '_qkv')
        conv = F.nn.gated_delta_net_convolution(qkv, view, weights['ssm_conv1d.weight'],
                                                conv_kernel_size=c.conv_kernel_size, name=name + '_convolution')
        convolved, updated = F.tensors.get_items(conv, 0, 1, name_prefix=name + '_conv')
        encodings = {
            part + '_weight_encoding': infos['gdn_' + part + '.weight'].quant_type
            for part in ('b', 'a') if infos['gdn_' + part + '.weight'].quant_type is not None
        }
        recurrent = F.nn.gated_delta_net_recurrent_core(
            updated, convolved, self.project(value, weights, infos, 'gdn_z.weight', name=name + '_z'), value,
            weights['gdn_b.weight'], weights['gdn_a.weight'], weights['ssm_a'], weights['ssm_dt.bias'],
            weights['ssm_norm.weight'], num_key_heads=c.num_key_heads, num_value_heads=c.num_value_heads,
            key_head_dim=c.key_head_dim, value_head_dim=c.gdn_value_head_dim, epsilon=c.epsilon,
            qk_norm_mode='add', qk_norm_epsilon=1e-6, value_head_order='tiled', output_gate='sigmoid',
            **encodings, name=name + '_recurrent')
        return self.project(F.tensors.get_item(recurrent, 0), weights, infos, 'ssm_out.weight',
                            name=name + '_out_proj'), state

    def full_attention(self, value, state, layer_id, advance, cosine, sine, weights, infos, name):
        from flagmega.importer.models.qwen4.gguf import rms_norm

        c, tokens = self.c, self.tokens
        def p(key):
            return self.project(value, weights, infos, key, name=name + '_' + key)
        query = F.tensors.reshape(p('attn_q_proj.weight'), (tokens, c.num_attention_heads, c.head_dim))
        gate = F.tensors.reshape(p('attn_gate_proj.weight'), (tokens, c.num_attention_heads, c.head_dim))
        key, val = (F.tensors.reshape(p(part), (tokens, c.num_key_value_heads, c.head_dim))
                    for part in ('attn_k.weight', 'attn_v.weight'))
        query = rms_norm(query, weights['attn_q_norm.weight'], c.epsilon, name=name + '_q_norm')
        key = rms_norm(key, weights['attn_k_norm.weight'], c.epsilon, name=name + '_k_norm')
        query, key = (F.nn.rope(x, cosine, sine, rotary_dim=c.rotary_dim, name=name + '_' + part + '_rope')
                      for part, x in (('q', query), ('k', key)))
        packed_q, packed_k, packed_v = (F.tensors.pack(x, 8, axis=-1) for x in (query, key, val))
        no_advance = F.builtin.scalar_const(tensor_type('bool', ()), False)
        layout = ('seq', 'head', 'dim')
        state = F.nn.update_paged_attention_kv_cache(packed_k, state, layer_id, no_advance, cache_kind='key',
                                                     layout=layout)
        state = F.nn.update_paged_attention_kv_cache(packed_v, state, layer_id, advance, cache_kind='value',
                                                     layout=layout)
        attended = F.nn.paged_attention(packed_q, state, layer_id, scale=c.head_dim ** -0.5, layout=layout,
                                        hidden_size=c.query_size)
        gated = F.math.mul(F.tensors.unpack(attended, axis=-1), F.math.sigmoid(gate))
        return self.project(F.tensors.reshape(gated, (tokens, c.query_size)), weights, infos,
                            'attn_output.weight', name=name + '_attention_output'), state

    def moe(self, value, weights, infos, name):
        importer, c, tokens = self.importer, self.c, self.tokens
        if infos['ffn_gate_inp.weight'].quant_type is not None:
            raise ImporterError('Qwen4 GGUF router must stay unquantized.')
        gate_key, up_key, down_key = 'ffn_gate_shexp.weight', 'ffn_up_shexp.weight', 'ffn_down_shexp.weight'
        shared_encodings = tuple(infos[key].quant_type for key in (gate_key, up_key, down_key))
        packed_key = importer.PACKED_EXPERT_KEY
        if packed_key in infos:
            expert_encoding, down_encoding = infos[packed_key].quant_type.split(':', 1)[1].split('/')
            return F.nn.quantized_moe_packed_shared_decode(
                value, weights['ffn_gate_inp.weight'], weights[packed_key], weights[gate_key],
                weights[up_key], weights[down_key], weights['ffn_gate_inp_shexp.weight'],
                top_k=c.num_experts_per_tok, intermediate_size=c.intermediate_size,
                gate_weight_encoding=expert_encoding, up_weight_encoding=expert_encoding,
                down_weight_encoding=down_encoding, shared_gate_weight_encoding=shared_encodings[0],
                shared_up_weight_encoding=shared_encodings[1], shared_down_weight_encoding=shared_encodings[2],
                name=name + '_moe_output')
        if (importer.fused_shared_expert and None not in shared_encodings
                and shared_encodings[0] == shared_encodings[1]):
            return F.nn.quantized_moe_shared_decode(
                value, weights['ffn_gate_inp.weight'], weights['ffn_gate_exps.weight'],
                weights['ffn_up_exps.weight'], weights['ffn_down_exps.weight'], weights[gate_key],
                weights[up_key], weights[down_key], weights['ffn_gate_inp_shexp.weight'],
                top_k=c.num_experts_per_tok,
                gate_weight_encoding=infos['ffn_gate_exps.weight'].quant_type,
                up_weight_encoding=infos['ffn_up_exps.weight'].quant_type,
                down_weight_encoding=infos['ffn_down_exps.weight'].quant_type,
                shared_gate_weight_encoding=shared_encodings[0], shared_up_weight_encoding=shared_encodings[1],
                shared_down_weight_encoding=shared_encodings[2], name=name + '_moe_output')
        routed = F.nn.quantized_moe_decode(
            value, weights['ffn_gate_inp.weight'], weights['ffn_gate_exps.weight'],
            weights['ffn_up_exps.weight'], weights['ffn_down_exps.weight'], top_k=c.num_experts_per_tok,
            gate_weight_encoding=infos['ffn_gate_exps.weight'].quant_type,
            up_weight_encoding=infos['ffn_up_exps.weight'].quant_type,
            down_weight_encoding=infos['ffn_down_exps.weight'].quant_type, name=name + '_routed_experts')
        if infos[gate_key].quant_type is not None and infos[up_key].quant_type is not None:
            scale = F.builtin.splat_const(
                tensor_type('float32', ((c.shared_intermediate_size + 127) // 128,
                                        (c.hidden_size + 127) // 128)), 1.0)
            shared = F.nn.matmul_glu(value, weights[gate_key], weights[up_key], scale, scale,
                                     activation='silu', weight_block_n=128, weight_block_k=128,
                                     gate_weight_encoding=infos[gate_key].quant_type,
                                     up_weight_encoding=infos[up_key].quant_type, name=name + '_shared_gate_up')
        else:
            gate = self.project(value, weights, infos, gate_key, name=name + '_shared_gate')
            up = self.project(value, weights, infos, up_key, name=name + '_shared_up')
            shared = F.math.mul(F.math.mul(gate, F.math.sigmoid(gate)), up)
        gate_signal = F.math.matmul(value, weights['ffn_gate_inp_shexp.weight'], transpose_b=True,
                                    name=name + '_shared_gate_signal')
        shared_gate = F.tensors.broadcast_to(F.math.sigmoid(gate_signal),
                                             shape=(tokens, c.shared_intermediate_size))
        shared = F.math.mul(shared, shared_gate, name=name + '_shared_gated')
        shared = self.project(shared, weights, infos, down_key, name=name + '_shared_down')
        return F.math.add(routed, shared, name=name + '_moe_output')

    def decoder(self, kind, infos, state_type, rotary_type, index):
        importer, tokens, hc, e = self.importer, self.tokens, self.hc, self.e
        phase = 'decode' if importer.execution_phase == 'decode' else 'prefill'
        name = phase + '_' + ('linear' if kind == 'linear_attention' else 'attention') + '_' + str(index)
        params = []

        def parameter(key, value_type):
            node = self.input(key, value_type, id=name + '_' + key.replace('.', '_'),
                              metadata={'function_parameter': name})
            params.append(node)
            return node

        streams = parameter('hidden', tensor_type('bfloat16', (tokens, hc, e)))
        state = parameter('state', state_type)
        layer_id = parameter('layer_id', tensor_type('int32', ()))
        if kind == 'full_attention':
            advance = parameter('advance_sequence', tensor_type('bool', ()))
            cosine, sine = (parameter(k, rotary_type) for k in ('rotary_cos', 'rotary_sin'))
        weights = {key: parameter(key, info.storage_type) for key, info in infos.items()}
        mixed, inject = self.hc_mix(streams, weights['hc_attn_norm.weight'], weights, infos,
                                    'hc_attn_down_inject.weight', 'hc_attn_up.weight',
                                    with_inject=True, name=name + '_hc_attn')
        if kind == 'linear_attention':
            attention, updated = self.linear_attention(mixed, state, layer_id, weights, infos, name)
        else:
            attention, updated = self.full_attention(mixed, state, layer_id, advance, cosine, sine,
                                                     weights, infos, name)
        streams = self.hc_combine(streams, attention, inject, name=name + '_attn_combine')
        mixed, inject = self.hc_mix(streams, weights['hc_ffn_norm.weight'], weights, infos,
                                    'hc_ffn_down_inject.weight', 'hc_ffn_up.weight',
                                    with_inject=True, name=name + '_hc_ffn')
        mlp = self.moe(mixed, weights, infos, name)
        output = self.hc_combine(streams, mlp, inject, name=name + '_ffn_combine')
        self.function(name, params, (output, updated),
                      attrs={'calling_convention': 'device', 'noinline': True, 'reusable': True})
        return name, tuple(infos)

    def layer_weights(self, layer, kind, keys, raw_infos):
        importer, c = self.importer, self.c
        prefix = f'blk.{layer}.'
        shapes = importer.weight_shapes(kind)
        raw = {key: self.weight_at(prefix + key, shapes[key]) for key in shapes}
        qg_rows = None
        if kind == 'full_attention':
            info = raw_infos['attn_q.weight']
            width = info.shape[-1] if info.quant_type is None else info.physical_shape[-1]
            qg_rows = F.tensors.reshape(raw['attn_q.weight'],
                                        (c.num_attention_heads, 2, c.head_dim, width),
                                        name=f'layer_{layer}_query_gate_rows')
        weights = {}
        for key in keys:
            if key in ('gdn_qkv.weight', 'gdn_z.weight'):
                packed = raw['attn_qkv_gate.weight']
                begin, end = ((0, c.conv_dim) if key == 'gdn_qkv.weight'
                              else (c.conv_dim, c.conv_dim + c.value_dim))
                weights[key] = F.tensors.slice(packed, starts=(begin, ), ends=(end, ), axes=(0, ),
                                               name=f'layer_{layer}_{key}')
            elif key in ('gdn_b.weight', 'gdn_a.weight'):
                packed = raw['ssm_beta_alpha.weight']
                begin, end = ((0, c.num_value_heads) if key == 'gdn_b.weight'
                              else (c.num_value_heads, 2 * c.num_value_heads))
                weights[key] = F.tensors.slice(packed, starts=(begin, ), ends=(end, ), axes=(0, ),
                                               name=f'layer_{layer}_{key}')
            elif key in ('attn_q_proj.weight', 'attn_gate_proj.weight'):
                width = qg_rows.type.shape[-1].fixed_value
                index = 0 if key == 'attn_q_proj.weight' else 1
                weights[key] = F.tensors.reshape(
                    F.tensors.slice(qg_rows, starts=(index, ), ends=(index + 1, ), axes=(1, )),
                    (c.query_size, width), name=f'layer_{layer}_{key}')
            elif key == 'ssm_conv1d.weight':
                weights[key] = F.tensors.reshape(raw[key], (c.conv_dim, 1, c.conv_kernel_size),
                                                 name=f'layer_{layer}_conv1d_rows')
            elif key == 'ffn_gate_inp_shexp.weight':
                weights[key] = F.tensors.cast(F.tensors.reshape(raw[key], (1, c.hidden_size)), 'bfloat16',
                                              name=f'layer_{layer}_shared_gate_row')
            elif key == importer.PACKED_EXPERT_KEY:
                gate_bank, up_bank, down_bank = (raw[k] for k in importer.EXPERT_KEYS)
                experts, rows, row_bytes = (d.fixed_value for d in gate_bank.type.shape)
                pair = F.tensors.concat(
                    *(F.tensors.reshape(bank, (experts, rows, 1, row_bytes),
                                        name=f'layer_{layer}_expert_{part}_rows')
                      for part, bank in (('gate', gate_bank), ('up', up_bank))),
                    axis=2, name=f'layer_{layer}_expert_gate_up_pairs')
                down_rows, down_bytes = (d.fixed_value for d in down_bank.type.shape[1:])
                weights[key] = F.tensors.concat(
                    F.tensors.reshape(pair, (experts, rows * 2 * row_bytes),
                                      name=f'layer_{layer}_expert_gate_up_block'),
                    F.tensors.reshape(down_bank, (experts, down_rows * down_bytes),
                                      name=f'layer_{layer}_expert_down_block'),
                    axis=1, name=f'layer_{layer}_expert_bank')
            else:
                weights[key] = raw[key]
        return weights

    def forward(self):
        importer, c, tokens, hc, e, rank = self.importer, self.c, self.tokens, self.hc, self.e, self.rank
        ids = self.input('input_ids', tensor_type('int32', (tokens, )), id='input_ids')
        ple_rows = self.input('ple_rows', tensor_type('int32', (tokens, c.ple_heads)), id='ple_rows')
        ple_table_rows = None
        if c.ple_layers and importer.ple_table_input:
            storage = importer.info('per_layer_token_embd.weight',
                                    (c.ple_table_rows, c.ple_head_dim)).storage_type
            ple_table_rows = self.input(
                'ple_table_rows', tensor_type(storage.dtype, (tokens * c.ple_heads, *storage.shape[1:])),
                id='ple_table_rows')
        entry_gdn = gdn = self.input('gated_delta_net_state', importer.gdn_config.ref_type, id='gdn_state')
        entry_paged = paged = self.input('paged_attention_state', importer.paged_config.ref_type,
                                         id='paged_state')
        entry_ple = ple = self.input('qwen4_ple_state', importer.ple_config.ref_type, id='ple_state')
        emb_key = 'token_embd.weight'
        emb_info = importer.info(emb_key, (c.vocab_size, c.hidden_size))
        embedding = self.weight_at(emb_key, emb_info.shape)
        attrs = {} if emb_info.quant_type is None else {'weight_encoding': emb_info.quant_type}
        hidden = F.nn.embedding(ids, embedding, padding_idx=c.padding_idx, **attrs, name='token_embedding')
        streams = F.tensors.broadcast_to(F.tensors.reshape(hidden, (tokens, 1, e)), shape=(tokens, hc, e),
                                         name='hc_streams')
        ple_emb = None
        if c.ple_layers:
            table_key = 'per_layer_token_embd.weight'
            table_info = importer.info(table_key, (c.ple_table_rows, c.ple_head_dim))
            table = ple_table_rows if ple_table_rows is not None else self.weight_at(table_key,
                                                                                     table_info.shape)
            table_attrs = {} if table_info.quant_type is None else {'weight_encoding': table_info.quant_type}
            flat_rows = F.tensors.reshape(ple_rows, (tokens * c.ple_heads, ), name='ple_rows_flat')
            gathered = F.nn.embedding(flat_rows, table, **table_attrs, name='ple_embedding')
            ple_emb = F.tensors.reshape(gathered, (tokens, c.ple_heads * c.ple_head_dim),
                                        name='ple_embedding_rows')
        positions = F.nn.rotary_embedding(hidden, paged, head_dim=c.rotary_dim, theta=c.rope_theta,
                                          name='position_embeddings')
        cosine, sine = F.tensors.get_items(positions, 0, 1, name_prefix='main_rotary')
        counts = Counter(c.layer_types[i] for i in importer.layers)
        indices, decoders = Counter(), {}
        ple_local = 0
        for layer in importer.layers:
            kind = c.layer_types[layer]
            prefix = f'blk.{layer}.'
            if layer in c.ple_layers:
                shapes = importer.ple_weight_shapes()
                ple_infos = {key: importer.info(prefix + key, shape) for key, shape in shapes.items()}
                ple_weights = {key: self.weight_at(prefix + key, shapes[key]) for key in shapes}
                view = F.nn.ple_state_slice(ple, F.builtin.scalar_const(tensor_type('int32', ()), ple_local),
                                            name=f'layer_{layer}_ple_state_view')
                streams, _ = self.ple_module(streams, ple_emb, view, ple_weights, ple_infos,
                                             name=f'layer_{layer}_ple')
                ple_local += 1
            shapes = importer.weight_shapes(kind)
            raw_infos = {key: importer.info(prefix + key, shape) for key, shape in shapes.items()}
            infos = importer._decoder_infos(kind, raw_infos)
            signature = (kind, tuple((key, str(info.storage_type), info.quant_type)
                                     for key, info in infos.items()))
            state = gdn if kind == 'linear_attention' else paged
            if signature not in decoders:
                decoders[signature] = self.decoder(kind, infos, state.type, cosine.type, len(decoders))
            name, keys = decoders[signature]
            local_layer = indices[kind]
            indices[kind] += 1
            weights = self.layer_weights(layer, kind, keys, raw_infos)
            args = [streams, state, F.builtin.scalar_const(tensor_type('int32', ()), local_layer)]
            if kind == 'full_attention':
                advance = F.builtin.scalar_const(tensor_type('bool', ()), indices[kind] == counts[kind])
                args.extend((advance, cosine, sine))
            args.extend(weights[key] for key in keys)
            call = F.builtin.call(
                *args, callee=name, result_type=TupleType((streams.type, state.type)), effect=effect(
                    'read_write',
                    'gated_delta_net_state' if kind == 'linear_attention' else 'paged_attention_kv_cache'),
                name=f'layer_{layer}_call', metadata={'layer_index': layer, 'state_layer_index': local_layer})
            streams, updated = F.tensors.get_items(call, 0, 1, name_prefix=f'layer_{layer}')
            if kind == 'linear_attention':
                gdn = updated
            else:
                paged = updated
        out_norm = self.weight_at('output_hc_norm.weight', (hc * e, ))
        out_shapes = {'output_hc_down.weight': (rank, hc * e), 'output_hc_up.weight': (hc * e, rank)}
        out_weights = {key: self.weight_at(key, shape) for key, shape in out_shapes.items()}
        out_infos = {key: importer.info(key, shape) for key, shape in out_shapes.items()}
        hidden, _ = self.hc_mix(streams, out_norm, out_weights, out_infos, 'output_hc_down.weight',
                                'output_hc_up.weight', with_inject=False, name='output_hc')
        if importer.execution_phase == 'prefill' and tokens > 1 and not importer.all_logits:
            hidden = F.tensors.slice(hidden, starts=(tokens - 1, ), ends=(tokens, ), axes=(0, ),
                                     name='prefill_last_hidden')
        lm_key = 'output.weight' if 'output.weight' in importer.checkpoint.keys else emb_key
        lm_info = importer.info(lm_key, (c.vocab_size, c.hidden_size))
        head = embedding if lm_key == emb_key else self.weight_at(lm_key, lm_info.shape)
        logits = self.project(hidden, {lm_key: head}, {lm_key: lm_info}, lm_key, name='logits',
                              output_dtype='float32')
        last = logits
        if importer.all_logits and tokens > 1:
            last = F.tensors.slice(logits, starts=(tokens - 1, ), ends=(tokens, ), axes=(0, ),
                                   name='prefill_last_logits')
        token = F.nn.greedy_sample(last, name='next_token')
        inputs = (ids, ple_rows) + ((ple_table_rows, ) if ple_table_rows is not None else ())
        self.function('main', (*inputs, entry_gdn, entry_paged, entry_ple), (logits, token, gdn, paged, ple))
