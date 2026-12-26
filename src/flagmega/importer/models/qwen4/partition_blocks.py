# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 partition attention, residual streams, and expert blocks."""

from __future__ import annotations

from flagmega.importer.ggml_decoder import rms_norm
from flagmega.ir import F, tensor_type


class _PartitionBlocks:
    """Qwen4 partition attention, residual streams, and expert blocks."""

    def cast(self, value, dtype: str, name: str):
        return (
            value
            if value.type.dtype.value == dtype
            else F.tensors.cast(value, dtype, rounding_contract="preserve", name=name)
        )

    def scaled(self, value, factor: float, *, name: str | None = None):
        return F.math.scale(value, scale=float(factor), name=name)

    def grouped_norm(self, value, weight, *, name: str):
        c, leading = self.c, self.leading
        grouped = F.tensors.reshape(value, (leading, c.hc_count, c.hidden_size))
        wide = F.tensors.cast(grouped, "float32") if grouped.type.dtype.value != "float32" else grouped
        stats = F.nn.norm_stats(wide, axis=-1, use_mean=False)
        ones = F.builtin.splat_const(tensor_type("float32", (c.hidden_size,)), 1.0)
        zeros = F.builtin.splat_const(tensor_type("float32", (c.hidden_size,)), 0.0)
        normed = F.nn.norm_apply(
            wide,
            stats,
            ones,
            zeros,
            axis=-1,
            epsilon=c.epsilon,
            use_mean=False,
            round_before_scale=False,
            output_dtype="float32",
        )
        w3 = F.tensors.reshape(F.tensors.cast(weight, "float32"), (1, c.hc_count, c.hidden_size))
        w3 = F.tensors.broadcast_to(w3, shape=(leading, c.hc_count, c.hidden_size), metadata=self.per_row_weight)
        return self.cast(F.math.mul(normed, w3), self.numerics.normalized, name=name)

    def weight_at(self, key: str, shape: tuple[int, ...], *, group=None, node_id=None):
        info = self.importer.info(key, shape)
        return self.weight(
            key,
            info.storage_type,
            key=key,
            source=info.source,
            id=node_id or ("w_" + key.replace(".", "_")),
            metadata={} if group is None else {"rdata_group": group},
        )

    def project(self, value, weights, infos, key, *, name, output_dtype=None, activation_quantization=None):
        encoding = infos[key].quant_type
        out_dt = output_dtype or self.numerics.projection_output
        if encoding is None:
            w = weights[key]
            x = self.cast(value, w.type.dtype.value, name + "_in_cast")
            return F.math.matmul(x, w, transpose_b=True, output_data_type=out_dt, name=name)
        n, k = infos[key].shape
        scale = F.builtin.splat_const(tensor_type("float32", ((n + 127) // 128, (k + 127) // 128)), 1.0)
        act_q = (
            {"activation_quantization": activation_quantization}
            if activation_quantization
            else self.quantization
        )
        return F.math.block_scaled_matmul(
            value,
            weights[key],
            scale,
            weight_block_n=128,
            weight_block_k=128,
            weight_encoding=encoding,
            output_data_type=out_dt,
            **act_q,
            name=name,
        )

    def hyper_mix(self, streams, weights, infos, *, key_prefix: str, inject: bool, name: str, rows_extent=None):
        c, numerics = self.c, self.numerics
        r_ext = self.leading if rows_extent is None else rows_extent
        hc_norm_w = weights[f"{key_prefix}.hc_norm.weight"]
        grouped = F.tensors.reshape(streams, (r_ext, c.hc_count, c.hidden_size))
        wide = F.tensors.cast(grouped, "float32") if grouped.type.dtype.value != "float32" else grouped
        stats = F.nn.norm_stats(wide, axis=-1, use_mean=False)
        ones = F.builtin.splat_const(tensor_type("float32", (c.hidden_size,)), 1.0)
        zeros = F.builtin.splat_const(tensor_type("float32", (c.hidden_size,)), 0.0)
        normed = F.nn.norm_apply(
            wide,
            stats,
            ones,
            zeros,
            axis=-1,
            epsilon=c.epsilon,
            use_mean=False,
            round_before_scale=False,
            output_dtype="float32",
        )
        w3 = F.tensors.reshape(F.tensors.cast(hc_norm_w, "float32"), (1, c.hc_count, c.hidden_size))
        w3 = F.tensors.broadcast_to(w3, shape=(r_ext, c.hc_count, c.hidden_size), metadata=self.per_row_weight)
        norm = self.cast(F.math.mul(normed, w3), numerics.normalized, name=f"{name}_norm")
        flat = F.tensors.reshape(norm, (r_ext, c.hc_width))
        down = self.project(flat, weights, infos, f"{key_prefix}.input_mix_weight_down.weight", name=f"{name}_down")
        down = F.math.silu(self.scaled(down, 1.0 / c.hc_count), name=f"{name}_down_silu")
        up = self.project(down, weights, infos, f"{key_prefix}.input_mix_weight_up.weight", name=f"{name}_up")
        gate = F.tensors.reshape(F.math.sigmoid(up, name=f"{name}_gate_sig"), (r_ext, c.hc_count, c.hidden_size))
        norm_f32 = self.cast(norm, "float32", f"{name}_norm_f32")
        gate_f32 = self.cast(gate, "float32", f"{name}_gate_f32")
        weighted = F.math.mul(norm_f32, gate_f32)
        mixed = F.math.reduce_sum(weighted, axes=(1,), keep_dims=False)
        mixed = self.cast(self.scaled(mixed, 1.0 / c.hc_count), numerics.normalized, name=f"{name}_mixed")
        if not inject:
            return mixed, None
        inj = self.project(flat, weights, infos, f"{key_prefix}.block_inject_weight.weight", name=f"{name}_inject")
        inj = self.scaled(F.math.sigmoid(self.scaled(inj, 1.0 / c.hc_count)), 2.0, name=f"{name}_inject_w")
        return mixed, inj

    def hyper_inject(self, streams, block_out, injection, *, name: str):
        c, leading = self.c, self.leading
        shape = (leading, c.hc_count, c.hidden_size)
        inj3 = F.tensors.broadcast_to(F.tensors.reshape(injection, (leading, c.hc_count, 1)), shape=shape)
        out3 = F.tensors.broadcast_to(
            F.tensors.reshape(self.cast(block_out, self.numerics.hidden, name + "_cast"), (leading, 1, c.hidden_size)),
            shape=shape,
        )
        delta = F.tensors.reshape(F.math.mul(inj3, out3), (leading, c.hc_width))
        return F.math.add(streams, delta, name=name)

    def apply_ple(self, streams, ple_rows, ple_state, ple_layer_idx, weights, infos, *, name: str):
        c, leading = self.c, self.leading
        key_proj = self.project(ple_rows, weights, infos, "ple.key_proj.weight", name=f"{name}_key_proj")
        key = self.grouped_norm(key_proj, weights["ple.norm_key.weight"], name=f"{name}_key")
        query = self.grouped_norm(streams, weights["ple.norm_query.weight"], name=f"{name}_query")
        val = self.project(ple_rows, weights, infos, "ple.value_proj.weight", name=f"{name}_value_proj")
        dot = F.math.reduce_sum(F.tensors.cast(F.math.mul(key, query), "float32"), axes=(-1,), keep_dims=False)
        gate = F.math.signed_root_sigmoid(self.scaled(dot, c.hidden_size**-0.5), name=f"{name}_gate")
        shape = (leading, c.hc_count, c.hidden_size)
        gate3 = F.tensors.broadcast_to(F.tensors.reshape(gate, (leading, c.hc_count, 1)), shape=shape)
        val3 = F.tensors.broadcast_to(F.tensors.reshape(val, (leading, 1, c.hidden_size)), shape=shape)
        raw = F.tensors.reshape(F.math.mul(gate3, val3), (leading, c.hc_width))
        norm_conv = F.tensors.reshape(
            self.grouped_norm(raw, weights["ple.norm_conv.weight"], name=f"{name}_conv_norm"),
            (leading, c.hc_width),
        )
        view = F.nn.gated_delta_net_state_slice(ple_state, ple_layer_idx, name=f"{name}_state_view")
        conv = F.nn.gated_delta_net_convolution(
            norm_conv,
            view,
            weights["ple.conv1d.weight"],
            conv_kernel_size=c.ple_expanded_kernel,
            round_products=False,
            round_before_activation=False,
            name=f"{name}_short_conv",
        )
        convolved, _ = F.tensors.get_items(conv, 0, 1, name_prefix=f"{name}_conv")
        added = F.math.add(raw, self.cast(convolved, raw.type.dtype.value, f"{name}_conv_cast"))
        injected = F.math.add(
            streams, self.cast(added, self.numerics.hidden, f"{name}_add_cast"), name=f"{name}_injected"
        )
        return injected, ple_state

    def linear_attention(self, value, state, layer_id, weights, infos, name: str):
        c, numerics = self.c, self.numerics

        def proj(key, x=value):
            return self.project(x, weights, infos, "linear_attn." + key + ".weight", name=name + "_" + key)

        view = F.nn.gated_delta_net_state_slice(state, layer_id, name=name + "_state_view")
        conv = F.nn.gated_delta_net_convolution(
            proj("in_proj_qkv"),
            view,
            weights["linear_attn.conv1d.weight"],
            conv_kernel_size=c.conv_kernel_size,
            round_products=False,
            round_before_activation=False,
            name=name + "_convolution",
        )
        convolved, updated = F.tensors.get_items(conv, 0, 1, name_prefix=name + "_conv")
        encodings = {
            part + "_weight_encoding": infos["linear_attn.in_proj_" + part + ".weight"].quant_type
            for part in ("b", "a")
            if infos["linear_attn.in_proj_" + part + ".weight"].quant_type is not None
        }
        if numerics.gate_quantization is not None and len(encodings) == 2:
            encodings["projection_activation_quantization"] = numerics.gate_quantization
        recurrent = F.nn.gated_delta_net_recurrent_core(
            updated,
            convolved,
            proj("in_proj_z"),
            value,
            weights["linear_attn.in_proj_b.weight"],
            weights["linear_attn.in_proj_a.weight"],
            weights["linear_attn.A_log"],
            weights["linear_attn.dt_bias"],
            weights["linear_attn.norm.weight"],
            num_key_heads=c.num_key_heads,
            num_value_heads=c.num_value_heads,
            key_head_dim=c.key_head_dim,
            value_head_dim=c.value_head_dim,
            epsilon=c.epsilon,
            qk_norm_mode=c.linear_qk_norm_mode,
            qk_norm_epsilon=c.linear_qk_norm_epsilon,
            norm_math_mode="accurate",
            output_gate=c.linear_output_gate,
            value_head_order=self.importer.checkpoint.config.get("gguf", {}).get("value_head_order", "tiled"),
            **encodings,
            name=name + "_recurrent",
        )
        return proj("out_proj", F.tensors.get_item(recurrent, 0)), state

    def full_attention(self, value, state, layer_id, advance, cosine, sine, weights, infos, name: str):
        c, leading, numerics = self.c, self.leading, self.numerics

        def proj(key):
            return self.project(value, weights, infos, "self_attn." + key + "_proj.weight", name=name + "_" + key)

        qg = F.tensors.reshape(proj("q"), (leading, c.num_attention_heads, 2, c.head_dim))
        query, gate = (
            F.tensors.reshape(
                F.tensors.slice(qg, starts=(i,), ends=(i + 1,), axes=(2,)),
                (leading, c.num_attention_heads, c.head_dim),
            )
            for i in (0, 1)
        )
        key, val = (
            F.tensors.reshape(proj(part), (leading, c.num_key_value_heads, c.head_dim)) for part in ("k", "v")
        )
        query = rms_norm(query, weights["self_attn.q_norm.weight"], c.epsilon, name=name + "_q_norm",
                         output_dtype=numerics.normalized, add_one=self.add_one_norm)
        key = rms_norm(key, weights["self_attn.k_norm.weight"], c.epsilon, name=name + "_k_norm",
                       output_dtype=numerics.normalized, add_one=self.add_one_norm)
        query, key = (
            F.nn.rope(x, cosine, sine, rotary_dim=c.rotary_dim, name=name + "_" + part + "_rope")
            for part, x in (("q", query), ("k", key))
        )
        packed_q, packed_k, packed_v = (F.tensors.pack(x, 8, axis=-1) for x in (query, key, val))
        no_advance = F.builtin.scalar_const(tensor_type("bool", ()), False)
        layout = ("seq", "head", "dim")
        state = F.nn.update_paged_attention_kv_cache(
            packed_k, state, layer_id, no_advance, cache_kind="key", layout=layout
        )
        state = F.nn.update_paged_attention_kv_cache(
            packed_v, state, layer_id, advance, cache_kind="value", layout=layout
        )
        rounding = (
            {}
            if numerics.attention_probability == "normalized"
            else {
                "probability_rounding": numerics.attention_probability,
                "softmax_block_size": numerics.attention_softmax_block,
            }
        )
        attended = F.nn.paged_attention(
            packed_q, state, layer_id, scale=c.head_dim**-0.5, layout=layout, hidden_size=c.query_size, **rounding
        )
        attended = F.tensors.unpack(attended, axis=-1)
        gate = F.math.sigmoid(gate)
        attended = F.math.mul(self.cast(attended, gate.type.dtype.value, name + "_attention_result"), gate)
        output = self.project(
            F.tensors.reshape(attended, (leading, c.query_size)),
            weights,
            infos,
            "self_attn.o_proj.weight",
            name=name + "_attention_output",
        )
        return output, state

    def moe_block(self, value, weights, infos, name: str):
        c, numerics = self.c, self.numerics
        gate_key = "mlp.shared_expert.gate_proj.weight"
        up_key = "mlp.shared_expert.up_proj.weight"
        if infos[gate_key].quant_type is not None and infos[up_key].quant_type is not None:
            n, k = infos[gate_key].shape
            scale = F.builtin.splat_const(tensor_type("float32", ((n + 127) // 128, (k + 127) // 128)), 1.0)
            shared_act = F.nn.matmul_glu(
                value,
                weights[gate_key],
                weights[up_key],
                scale,
                scale,
                activation="silu",
                weight_block_n=128,
                weight_block_k=128,
                gate_weight_encoding=infos[gate_key].quant_type,
                up_weight_encoding=infos[up_key].quant_type,
                **self.quantization,
                name=name + "_shared_gate_up",
            )
        else:
            sg = self.project(value, weights, infos, gate_key, name=name + "_shared_gate")
            su = self.project(value, weights, infos, up_key, name=name + "_shared_up")
            shared_act = F.math.mul(F.math.silu(sg), su)
        shared = self.project(
            shared_act, weights, infos, "mlp.shared_expert.down_proj.weight", name=name + "_shared_down"
        )
        fallback_act_q = None if numerics.activation_quantization == "fp16_hmx" else numerics.activation_quantization
        return F.nn.routed_experts(
            value,
            weights["mlp.gate.weight"],
            weights["mlp.experts.gate_proj"],
            weights["mlp.experts.up_proj"],
            weights["mlp.experts.down_proj"],
            shared,
            weights["mlp.shared_expert_gate.weight"] if c.shared_expert_gated else None,
            None,
            top_k=c.num_experts_per_tok,
            intermediate_size=c.moe_intermediate_size,
            gate_encoding=infos["mlp.experts.gate_proj"].quant_type,
            up_encoding=infos["mlp.experts.up_proj"].quant_type,
            down_encoding=infos["mlp.experts.down_proj"].quant_type,
            activation_quantization=numerics.moe_quantization or fallback_act_q,
            normalize=c.norm_topk_prob,
            scoring="softmax",
            scaling=1.0,
            name=name + "_routed_experts",
        )
