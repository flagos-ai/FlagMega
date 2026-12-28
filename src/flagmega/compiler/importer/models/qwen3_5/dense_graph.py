# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build dense hybrid-attention graphs and their draft inputs."""

from __future__ import annotations

from collections import Counter

from flagmega.compiler.importer.blocks.attention import apply_rotary, scalar_storage, vectorize_storage
from flagmega.compiler.importer.blocks.ffn import scaled_gate_up, scaled_projection
from flagmega.compiler.importer.blocks.recurrent import gated_delta_net, gdn_convolution
from flagmega.ir import DType, F, Module, TupleType, VectorType, effect, tensor_type


class _Qwen35DenseGraph(Module):
    def __init__(self, importer, tokens, leading, *, metadata):
        super().__init__(dialect="high_level", stage="imported", entry="main", metadata=metadata)
        self._c = importer.config
        self._importer = importer
        self._leading = leading
        self._tokens = tokens

    def weight_at(self, key, shape, *, group=None):
        importer = self._importer
        info = importer.info(key, shape)
        return self.weight(key, info.storage_type, key=key, source=info.source, id='w_' + key.replace('.', '_'),
                           metadata={} if group is None else {'rdata_group': group})

    def project(self, value, weights, infos, key, *, name, output_dtype=None):
        encoding = infos[key].quant_type
        if encoding is None:
            return F.math.matmul(value, weights[key], transpose_b=True, output_data_type=output_dtype,
                                 name=name)
        n, k = infos[key].shape
        scale = F.builtin.splat_const(tensor_type('float32', ((n + 127) // 128, (k + 127) // 128)), 1.0)
        return scaled_projection(value, weights[key], scale, weight_block_n=128, weight_block_k=128,
                                          weight_encoding=encoding, output_data_type=output_dtype, name=name)

    def linear_attention(self, value, state, layer_id, weights, infos, name, state_out=None):
        c = self._c
        importer = self._importer
        def p(key, x=value):
            return self.project(x, weights, infos, 'linear_attn.' + key + '.weight', name=name +
                '_' + key)
        view = F.nn.gated_delta_net_state_slice(state, layer_id, name=name + '_state_view')
        view_out = (F.nn.gated_delta_net_state_slice(state_out, layer_id, name=name + '_state_out_view')
                    if state_out is not None else None)
        qkv = p('in_proj_qkv')
        conv = gdn_convolution(
            qkv, view, weights['linear_attn.conv1d.weight'],
            kernel_size=c.conv_kernel_size, name=name + '_convolution', output_view=view_out,
        )
        convolved = F.tensors.get_item(conv, 0, name=name + '_conv_0')
        updated = (view if view_out is not None else F.tensors.get_item(conv, 1, name=name + '_conv_1'))
        encodings = {
            part + '_weight_encoding': infos['linear_attn.in_proj_' + part + '.weight'].quant_type
            for part in ('b', 'a')
            if infos['linear_attn.in_proj_' + part + '.weight'].quant_type is not None
        }
        recurrent = gated_delta_net(
            updated,
            convolved,
            p("in_proj_z"),
            value,
            weights["linear_attn.in_proj_b.weight"],
            weights["linear_attn.in_proj_a.weight"],
            weights["linear_attn.A_log"],
            weights["linear_attn.dt_bias"],
            weights["linear_attn.norm.weight"],
            state_out=view_out,
            num_key_heads=c.num_key_heads,
            num_value_heads=c.num_value_heads,
            key_head_dim=c.key_head_dim,
            value_head_dim=c.value_head_dim,
            epsilon=c.epsilon,
            value_head_order=importer.checkpoint.config.get("gguf", {}).get("value_head_order", "grouped"),
            **encodings,
            name=name + "_recurrent",
        )
        output = p("out_proj", F.tensors.get_item(recurrent, 0))
        return (
            output,
            state if state_out is None else state_out,
            (qkv, value) if importer.expose_gdn_trace else (),
        )

    def full_attention(
        self, value, state, layer_id, advance, cosine, sine, weights, infos, name, key_bias=None
    ):
        from flagmega.compiler.importer.models.qwen3_5.dense import rms_norm

        c = self._c
        importer = self._importer
        leading = self._leading
        def p(key):
            return self.project(value, weights, infos, 'self_attn.' + key + '_proj.weight', name=name + '_'
                + key)
        if not importer.mtp_kv_sync:
            # Qwen stores [query, gate] rows interleaved per head.
            qg = F.tensors.reshape(p('q'), (leading, c.num_attention_heads, 2, c.head_dim))
            query, gate = (F.tensors.reshape(F.tensors.slice(qg, starts=(i,), ends=(i + 1,), axes=(2,)),
                                             (leading, c.num_attention_heads, c.head_dim))
                           for i in (0, 1))
        key, val = (F.tensors.reshape(p(part), (leading, c.num_key_value_heads, c.head_dim))
                    for part in ('k', 'v'))
        if not importer.mtp_kv_sync:
            query = rms_norm(query, weights['self_attn.q_norm.weight'], c.epsilon, name=name + '_q_norm')
        key = rms_norm(key, weights['self_attn.k_norm.weight'], c.epsilon,
                       name=name + '_k_norm', zero_bias=key_bias)
        if not importer.mtp_kv_sync:
            query = apply_rotary(query, cosine, sine, rotary_dim=c.rotary_dim, name=name + '_q_rope')
        key = apply_rotary(key, cosine, sine, rotary_dim=c.rotary_dim, name=name + '_k_rope')
        if not importer.mtp_kv_sync:
            packed_q = vectorize_storage(query, 8, axis=-1)
        packed_k, packed_v = (vectorize_storage(x, 8, axis=-1) for x in (key, val))
        no_advance = F.builtin.scalar_const(tensor_type('bool', ()), False)
        layout = ('seq', 'head', 'dim')
        state = F.nn.update_paged_attention_kv_cache(packed_k, state, layer_id, no_advance, cache_kind='key',
                                                     layout=layout)
        state = F.nn.update_paged_attention_kv_cache(packed_v, state, layer_id, advance, cache_kind='value',
                                                     layout=layout)
        if importer.mtp_kv_sync:
            return key, state
        attended = F.nn.paged_attention(packed_q, state, layer_id, scale=c.head_dim**-0.5, layout=layout,
                                        hidden_size=c.query_size)
        gated = F.math.mul(scalar_storage(attended, axis=-1), F.math.sigmoid(gate))
        gated = F.tensors.reshape(gated, (leading, c.query_size))
        output = self.project(gated, weights, infos, 'self_attn.o_proj.weight', name=name + '_attention_output')
        return output, state

    def decoder(self, kind, infos, state_type, rotary_type, index):
        from flagmega.compiler.importer.models.qwen3_5.dense import rms_norm

        c = self._c
        importer = self._importer
        tokens = self._tokens
        name = 'decode_' + ('linear' if kind == 'linear_attention' else 'attention') + '_' + str(index)
        params = []

        def parameter(key, value_type):
            node = self.input(key, value_type, id=name + '_' + key.replace('.', '_'),
                              metadata={'function_parameter': name})
            params.append(node)
            return node

        hidden = parameter('hidden', tensor_type('bfloat16', (tokens, c.hidden_size)))
        state = parameter('state', state_type)
        layer_id = parameter('layer_id', tensor_type('int32', ()))
        state_out = (parameter('state_out', state_type)
                     if kind == 'linear_attention' and importer.gdn_out_of_place else None)
        if kind == 'full_attention':
            advance = (parameter('advance_sequence', tensor_type('bool', ())) if importer.batch is None
                       else F.builtin.scalar_const(tensor_type('bool', ()), False))
            cosine, sine = (parameter(k, rotary_type) for k in ('rotary_cos', 'rotary_sin'))
            key_bias = None
            if importer.mtp_kv_sync:
                # A literal at the call site keeps the +0 bias off the readonly pool.
                zero = parameter('key_bias', tensor_type('float32', ()))
                key_bias = F.tensors.broadcast_to(zero, shape=(1,))
        weights = {key: parameter(key, info.storage_type) for key, info in infos.items()}
        normalized = rms_norm(hidden, weights['input_layernorm.weight'], c.epsilon, name=name + '_input_norm')
        trace = ()
        if kind == 'linear_attention':
            attention, updated, trace = self.linear_attention(normalized, state, layer_id, weights, infos,
                                                              name, state_out)
        else:
            attention, updated = self.full_attention(normalized, state, layer_id, advance, cosine, sine,
                                                     weights, infos, name, key_bias)
        if importer.mtp_kv_sync:
            self.function(name, params, (attention, updated),
                          attrs={'calling_convention': 'device', 'noinline': True, 'reusable': True})
            return name, tuple(infos), ()
        residual = F.math.add(hidden, attention, name=name + '_attention_residual')
        normalized = rms_norm(residual, weights['post_attention_layernorm.weight'], c.epsilon,
                              name=name + '_post_norm')
        gate_key, up_key = 'mlp.gate_proj.weight', 'mlp.up_proj.weight'
        if infos[gate_key].quant_type is not None and infos[up_key].quant_type is not None:
            scale = F.builtin.splat_const(
                tensor_type('float32', ((c.intermediate_size + 127) // 128, (c.hidden_size + 127) // 128)), 1.0)
            mlp = scaled_gate_up(normalized, weights[gate_key], weights[up_key], scale, scale,
                                  activation='silu', weight_block_n=128, weight_block_k=128,
                                  gate_weight_encoding=infos[gate_key].quant_type,
                                  up_weight_encoding=infos[up_key].quant_type, name=name + '_mlp_gate_up')
        else:
            gate = self.project(normalized, weights, infos, gate_key, name=name + '_mlp_gate')
            up = self.project(normalized, weights, infos, up_key, name=name + '_mlp_up')
            mlp = F.math.mul(F.math.mul(gate, F.math.sigmoid(gate)), up)
        mlp = self.project(mlp, weights, infos, 'mlp.down_proj.weight', name=name + '_mlp_down')
        output = F.math.add(residual, mlp, name=name + '_output')
        self.function(name, params, (output, updated, *trace),
                      attrs={'calling_convention': 'device', 'noinline': True, 'reusable': True})
        return name, tuple(infos), tuple(value.type for value in trace)

    def forward(self):
        c = self._c
        importer = self._importer
        tokens = self._tokens
        ids = self.input('input_ids', tensor_type('int32', (tokens, )), id='input_ids')
        positions = self.input('positions', ids.type, id='positions') if importer.batch is not None else None
        logits_indices = (self.input('logits_indices', tensor_type('int32', (importer.batch.logits_rows,)),
                                     id='logits_indices') if importer.batch is not None else None)
        token_parameters = (ids, positions, logits_indices) if importer.batch is not None else (ids,)
        entry_gdn = gdn = (self.input('gated_delta_net_state', importer.gdn_config.ref_type, id='gdn_state')
                           if not importer.mtp else None)
        entry_gdn_out = gdn_out = (
            self.input('gated_delta_net_state_out', importer.gdn_config.ref_type, id='gdn_state_out')
            if importer.gdn_out_of_place else None
        )
        entry_paged = paged = self.input('paged_attention_state', importer.paged_config.ref_type,
                                         id='paged_state')
        emb_key = importer.model_prefix + 'embed_tokens.weight'
        mtp_prefix = f'{importer.model_prefix}layers.{c.num_hidden_layers}.nextn.'
        if importer.mtp and mtp_prefix + 'embed_tokens.weight' in importer.checkpoint.keys:
            emb_key = mtp_prefix + 'embed_tokens.weight'
        emb_info = importer.info(emb_key, (c.vocab_size, c.hidden_size))
        embedding = self.weight_at(emb_key, emb_info.shape)
        attrs = {} if emb_info.quant_type is None else {'weight_encoding': emb_info.quant_type}
        hidden = F.nn.embedding(ids, embedding, padding_idx=c.padding_idx, **attrs, name='token_embedding')
        if importer.mtp:
            hidden, h_input = self._build_mtp_input_state(importer, tokens, c, mtp_prefix, hidden)
        rotary = F.nn.rotary_embedding(
            hidden, paged if positions is None else positions, head_dim=c.rotary_dim, theta=c.rope_theta,
            name='position_embeddings',
        )
        cosine, sine = F.tensors.get_items(rotary, 0, 1, name_prefix='main_rotary')
        counts = Counter(c.layer_types[i] for i in importer.layers)
        indices, decoders = Counter(), {}
        traces = []
        for layer in importer.layers:
            kind = c.layer_types[layer]
            shapes = c.weight_shapes(kind)
            if importer.mtp_kv_sync:
                shapes = {key: shape for key, shape in shapes.items()
                          if not key.startswith(('mlp.', 'post_attention_layernorm.', 'self_attn.o_proj.',
                                                 'self_attn.q_proj.', 'self_attn.q_norm.'))}
            prefix = f'{importer.model_prefix}layers.{layer}.'
            infos = {key: importer.info(prefix + key, shape) for key, shape in shapes.items()}
            signature = (kind,
                         tuple((key, str(info.storage_type), info.quant_type) for key, info in infos.items()))
            state = gdn if kind == 'linear_attention' else paged
            if signature not in decoders:
                decoders[signature] = self.decoder(kind, infos, state.type, cosine.type, len(decoders))
            name, keys, trace_types = decoders[signature]
            local_layer = indices[kind]
            indices[kind] += 1
            weights = {key: self.weight_at(prefix + key, shapes[key]) for key in keys}
            args = [hidden, state, F.builtin.scalar_const(tensor_type('int32', ()), local_layer)]
            if kind == 'full_attention':
                if importer.batch is None:
                    args.append(F.builtin.scalar_const(tensor_type('bool', ()), indices[kind] == counts[kind]))
                args.extend((cosine, sine))
                if importer.mtp_kv_sync:
                    args.append(F.builtin.scalar_const(tensor_type('float32', ()), 0.0))
            elif gdn_out is not None:
                args.append(gdn_out)
            args.extend(weights[key] for key in keys)
            hidden_type = (tensor_type('bfloat16', (tokens, c.num_key_value_heads, c.head_dim))
                           if importer.mtp_kv_sync else hidden.type)
            call = F.builtin.call(
                *args,
                callee=name,
                result_type=TupleType((hidden_type, state.type, *trace_types)),
                effect=effect(
                    "read_write",
                    "gated_delta_net_state" if kind == "linear_attention" else "paged_attention_kv_cache",
                ),
                name=f"layer_{layer}_call",
                metadata={"layer_index": layer, "state_layer_index": local_layer},
            )
            hidden, updated = F.tensors.get_items(call, 0, 1, name_prefix=f"layer_{layer}")
            if kind == "linear_attention":
                if gdn_out is None:
                    gdn = updated
                else:
                    gdn_out = updated
                if trace_types:
                    traces.extend((
                        F.tensors.get_item(call, 2, name=f'gdn_trace_qkv_{local_layer}'),
                        F.tensors.get_item(call, 3, name=f'gdn_trace_input_{local_layer}'),
                    ))
            else:
                paged = updated
        if importer.mtp_kv_sync:
            self.function('main', (ids, h_input, entry_paged), (hidden, paged))
            return
        self._output_head(token_parameters, logits_indices, hidden, embedding, emb_key, mtp_prefix,
                          entry_gdn, entry_gdn_out, entry_paged, gdn, gdn_out, paged, traces,
                          h_input if importer.mtp else None)

    def _output_head(self, token_parameters, logits_indices, hidden, embedding, emb_key, mtp_prefix,
                     entry_gdn, entry_gdn_out, entry_paged, gdn, gdn_out, paged, traces, h_input):
        from flagmega.compiler.importer.models.qwen3_5.dense import rms_norm

        importer, c = self._importer, self._c
        norm_key = importer.model_prefix + 'norm.weight'
        if importer.mtp and mtp_prefix + 'shared_head_norm.weight' in importer.checkpoint.keys:
            norm_key = mtp_prefix + 'shared_head_norm.weight'
        norm = self.weight_at(norm_key, (c.hidden_size, ))
        if logits_indices is not None:
            hidden = F.tensors.gather(hidden, logits_indices, axis=0, name="select_logits_hidden",
                                      metadata={"valid_logits_indices": True})
        hidden = rms_norm(hidden, norm, c.epsilon, name='final_norm')
        lm_key = ('lm_head.weight' if 'lm_head.weight' in importer.checkpoint.keys else
                  importer.model_prefix + 'embed_tokens.weight')
        if importer.mtp and mtp_prefix + 'shared_head_head.weight' in importer.checkpoint.keys:
            lm_key = mtp_prefix + 'shared_head_head.weight'
        lm_info = importer.info(lm_key, (c.vocab_size, c.hidden_size))
        head = embedding if lm_key == emb_key else self.weight_at(lm_key, lm_info.shape)
        logits = self.project(hidden, {lm_key: head}, {lm_key: lm_info}, lm_key, name='logits',
                              output_dtype='float32')
        token = F.nn.greedy_sample(logits, name='next_token')
        if importer.mtp:
            self.function('main', (*token_parameters, h_input, entry_paged), (logits, token, hidden, paged))
        else:
            parameters = (*token_parameters, entry_gdn, entry_paged)
            if entry_gdn_out is not None:
                parameters += (entry_gdn_out,)
            outputs = (logits, token, *((hidden,) if importer.expose_hidden else ()),
                       gdn if gdn_out is None else gdn_out, paged, *traces)
            self.function('main', parameters, outputs)

    def _build_mtp_input_state(self, importer, tokens, c, mtp_prefix, hidden):
        from flagmega.compiler.importer.models.qwen3_5.dense import rms_norm

        lanes = importer.mtp_hidden_lanes
        h_type = (tensor_type('bfloat16', (tokens, c.hidden_size)) if lanes == 1 else
                  tensor_type(VectorType(DType.BFLOAT16, (lanes,)), (tokens, c.hidden_size // lanes)))
        h_input = self.input('hidden_input', h_type, id='hidden_input')
        h_value = h_input if lanes == 1 else scalar_storage(h_input, axis=-1)
        e_norm = rms_norm(hidden, self.weight_at(mtp_prefix + 'enorm.weight', (c.hidden_size,)),
                          c.epsilon, name='mtp_enorm')
        h_norm = rms_norm(h_value, self.weight_at(mtp_prefix + 'hnorm.weight', (c.hidden_size,)),
                          c.epsilon, name='mtp_hnorm')
        split_keys = tuple(mtp_prefix + 'eh_' + role + '.weight' for role in ('e', 'h'))
        if all(key in importer.checkpoint.keys for key in split_keys):
            parts = []
            for value, key in zip((e_norm, h_norm), split_keys, strict=True):
                info = importer.info(key, (c.hidden_size, c.hidden_size))
                parts.append(self.project(value, {key: self.weight_at(key, info.shape)},
                                          {key: info}, key, name='mtp_' + key.rsplit('.', 2)[1],
                                          output_dtype='float32'))
            hidden = F.tensors.cast(F.math.add(*parts), 'bfloat16', name='mtp_eh_proj')
        else:
            concat = F.tensors.concat(e_norm, h_norm, axis=-1, name='mtp_concat')
            proj_key = mtp_prefix + 'eh_proj.weight'
            proj_info = importer.info(proj_key, (c.hidden_size, 2 * c.hidden_size))
            hidden = self.project(concat, {proj_key: self.weight_at(proj_key, proj_info.shape)},
                                  {proj_key: proj_info}, proj_key, name='mtp_eh_proj')
        return hidden, h_input
