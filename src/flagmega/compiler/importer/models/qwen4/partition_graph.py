# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build Qwen4 GGML decoder partitions and boundary values."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from flagmega.compiler.importer.models.qwen4.partition_blocks import _PartitionBlocks
from flagmega.ir import F, Module, TupleType, effect, tensor_type
from flagmega.ir.schemas.constant_recipe import CONSTANT_FOLDING

if TYPE_CHECKING:
    from flagmega.compiler.importer.models.qwen4.partition import Qwen4ExpImporter


class _Qwen4ExpGraph(_PartitionBlocks, Module):

    def __init__(self, importer: Qwen4ExpImporter, **kwargs):
        self.importer = importer
        self.c = importer.config
        self.numerics = importer.numerics
        self.tokens = self.leading = importer.num_tokens
        self.quantization = (
            {}
            if self.numerics.activation_quantization is None
            else {"activation_quantization": self.numerics.activation_quantization}
        )
        # One copy of a norm weight per row would grow the constants with the chunk length.
        self.per_row_weight = {CONSTANT_FOLDING: "never"}
        self.add_one_norm = False  # GGUF qwen4exp folds (1 + w) into every norm weight.
        super().__init__(**kwargs)


    def decoder(self, kind: str, infos, state_type, cosine_type, variant: int, *, has_ple: bool, ple_state_type=None):
        c, tokens, numerics = self.c, self.tokens, self.numerics
        name = f"{'linear' if kind == 'linear_attention' else 'full'}_moe_{'ple_' if has_ple else ''}decoder_{variant}"
        streams = self.input("hidden", tensor_type(numerics.hidden, (tokens, c.hc_width)), id=f"{name}_hidden")
        state = self.input("state", state_type, id=f"{name}_state")
        layer_id = self.input("layer_id", tensor_type("int32", ()), id=f"{name}_layer_id")
        params = [streams, state, layer_id]
        if kind == "full_attention":
            advance = self.input("advance", tensor_type("bool", ()), id=f"{name}_advance")
            cosine = self.input("cosine", cosine_type, id=f"{name}_cosine")
            sine = self.input("sine", cosine_type, id=f"{name}_sine")
            params.extend((advance, cosine, sine))
        ple_rows = ple_state = ple_layer_id = None
        if has_ple:
            ple_rows = self.input("ple_rows", tensor_type("float32", (tokens, c.ple_embed_dim)), id=f"{name}_ple_rows")
            ple_state = self.input("ple_state", ple_state_type, id=f"{name}_ple_state")
            ple_layer_id = self.input("ple_layer_id", tensor_type("int32", ()), id=f"{name}_ple_layer_id")
            params.extend((ple_rows, ple_state, ple_layer_id))
        weights = {
            key: self.input(key.replace(".", "_"), info.storage_type, id=f"{name}_{key.replace('.', '_')}")
            for key, info in infos.items()
        }
        params.extend(weights.values())
        updated_ple = ple_state
        if has_ple:
            streams, updated_ple = self.apply_ple(
                streams, ple_rows, ple_state, ple_layer_id, weights, infos, name=f"{name}_ple"
            )
        attn_in, attn_inj = self.hyper_mix(
            streams, weights, infos, key_prefix="hc_attn", inject=True, name=f"{name}_hc_attn"
        )
        if kind == "linear_attention":
            attn_out, updated = self.linear_attention(attn_in, state, layer_id, weights, infos, name)
        else:
            attn_out, updated = self.full_attention(
                attn_in, state, layer_id, advance, cosine, sine, weights, infos, name
            )
        streams = self.hyper_inject(streams, attn_out, attn_inj, name=f"{name}_after_attn")
        ffn_in, ffn_inj = self.hyper_mix(
            streams, weights, infos, key_prefix="hc_ffn", inject=True, name=f"{name}_hc_ffn"
        )
        ffn_out = self.moe_block(ffn_in, weights, infos, name)
        streams = self.hyper_inject(streams, ffn_out, ffn_inj, name=f"{name}_output")
        outputs = (streams, updated, updated_ple) if has_ple else (streams, updated)
        self.function(
            name, params, outputs, attrs={"calling_convention": "device", "noinline": True, "reusable": True}
        )
        return name, tuple(infos)

    def _entry_inputs(self, emb_key, emb_info):
        importer, c, tokens, leading, numerics = self.importer, self.c, self.tokens, self.leading, self.numerics
        streams = None
        if importer.part in ("middle", "suffix"):
            first_in = streams = self.input("hidden", tensor_type(numerics.hidden, (tokens, c.hc_width)), id="hidden")
        elif importer.host_embedding:
            first_in = self.input(
                "input_embeds", tensor_type(numerics.hidden, (tokens, c.hidden_size)), id="input_embeds"
            )
        else:
            first_in = self.input("input_ids", tensor_type("int32", (tokens,)), id="input_ids")
        gdn = self.input("gated_delta_net_state", importer.gdn_config.ref_type, id="gdn_state")
        paged = self.input("paged_attention_state", importer.paged_config.ref_type, id="paged_state")
        ple_rows = ple_state = None
        if importer.imported_ple_layers:
            ple_rows = self.input("ple_rows", tensor_type("float32", (tokens, c.ple_embed_dim)), id="ple_rows")
            ple_state = self.input("ple_conv_state", importer.ple_conv_config.ref_type, id="ple_conv_state")
        last_row = (
            self.input("last_row", tensor_type("int32", (1,)), id="last_row")
            if importer.last_logits and isinstance(tokens, int) and tokens > 1
            else None
        )
        if importer.part in (None, "prefix"):
            if importer.host_embedding:
                embed = first_in
            else:
                embedding = self.weight_at(emb_key, emb_info.shape)
                attrs = {} if emb_info.quant_type is None else {"weight_encoding": emb_info.quant_type}
                if emb_info.quant_type is not None and numerics.hidden != "bfloat16":
                    attrs["output_data_type"] = numerics.hidden
                embed = F.nn.embedding(
                    first_in, embedding, padding_idx=c.padding_idx, **attrs, name="token_embedding"
                )
            streams = F.tensors.reshape(
                F.tensors.broadcast_to(
                    F.tensors.reshape(embed, (leading, 1, c.hidden_size)),
                    shape=(leading, c.hc_count, c.hidden_size),
                ),
                (leading, c.hc_width),
                name="hc_init",
            )
        return first_in, streams, gdn, paged, ple_rows, ple_state, last_row

    def forward(self):
        importer, c, leading, numerics = self.importer, self.c, self.leading, self.numerics
        emb_key = importer.model_prefix + "embed_tokens.weight"
        emb_info = importer.info(emb_key, (c.vocab_size, c.hidden_size))
        first_in, streams, entry_gdn, entry_paged, ple_rows, entry_ple, last_row = self._entry_inputs(
            emb_key, emb_info
        )
        gdn, paged, ple_state = entry_gdn, entry_paged, entry_ple
        counts = Counter(c.layer_types[i] for i in importer.layers)
        cosine = sine = None
        if counts["full_attention"] > 0:
            positions = F.nn.rotary_embedding(
                streams, paged, head_dim=c.rotary_dim, theta=c.rope_theta, name="position_embeddings"
            )
            cosine, sine = F.tensors.get_items(positions, 0, 1, name_prefix="main_rotary")
        indices, decoders = Counter(), {}
        ple_cursor = 0
        for layer in importer.layers:
            kind = c.layer_types[layer]
            has_ple = layer in c.ple_layers
            shapes = c.weight_shapes(kind, has_ple=has_ple)
            prefix = f"{importer.model_prefix}layers.{layer}."
            infos = {key: importer.info(prefix + key, shape) for key, shape in shapes.items()}
            signature = (
                kind,
                has_ple,
                tuple((key, str(info.storage_type), info.quant_type) for key, info in infos.items()),
            )
            state = gdn if kind == "linear_attention" else paged
            if signature not in decoders:
                decoders[signature] = self.decoder(
                    kind,
                    infos,
                    state.type,
                    None if cosine is None else cosine.type,
                    len(decoders),
                    has_ple=has_ple,
                    ple_state_type=None if not has_ple else ple_state.type,
                )
            name, keys = decoders[signature]
            local_layer = indices[kind]
            indices[kind] += 1
            weights = {key: self.weight_at(prefix + key, shapes[key]) for key in keys}
            args = [streams, state, F.builtin.scalar_const(tensor_type("int32", ()), local_layer)]
            if kind == "full_attention":
                advance = F.builtin.scalar_const(tensor_type("bool", ()), indices[kind] == counts[kind])
                args.extend((advance, cosine, sine))
            if has_ple:
                args.extend((ple_rows, ple_state, F.builtin.scalar_const(tensor_type("int32", ()), ple_cursor)))
                ple_cursor += 1
            args.extend(weights[key] for key in keys)
            res_fields = (streams.type, state.type, ple_state.type) if has_ple else (streams.type, state.type)
            eff = effect(
                "read_write",
                "gated_delta_net_state" if (kind == "linear_attention" or has_ple) else "paged_attention_kv_cache",
            )
            call = F.builtin.call(
                *args,
                callee=name,
                result_type=TupleType(res_fields),
                effect=eff,
                name=f"layer_{layer}_call",
                metadata={"layer_index": layer, "state_layer_index": local_layer},
            )
            if has_ple:
                streams, updated, ple_state = F.tensors.get_items(call, 0, 1, 2, name_prefix=f"layer_{layer}")
            else:
                streams, updated = F.tensors.get_items(call, 0, 1, name_prefix=f"layer_{layer}")
            if kind == "linear_attention":
                gdn = updated
            else:
                paged = updated

        entry_inputs = [first_in, entry_gdn, entry_paged]
        if entry_ple is not None:
            entry_inputs.extend((ple_rows, entry_ple))
        if last_row is not None:
            entry_inputs.append(last_row)
        state_outputs = [gdn, paged] + ([ple_state] if ple_state is not None else [])
        if importer.part in ("prefix", "middle"):
            self.function("main", tuple(entry_inputs), (streams, *state_outputs))
            return

        # Final output hyper-connection mixer + LM head.
        out_shapes = {
            "output_hc.hc_norm.weight": (c.hc_width,),
            "output_hc.input_mix_weight_down.weight": (c.hc_low_rank, c.hc_width),
            "output_hc.input_mix_weight_up.weight": (c.hc_width, c.hc_low_rank),
        }
        out_infos = {k: importer.info(importer.model_prefix + k, sh) for k, sh in out_shapes.items()}
        out_weights = {k: self.weight_at(importer.model_prefix + k, sh) for k, sh in out_shapes.items()}
        head_streams = streams
        head_rows = leading
        if last_row is not None:
            head_streams = F.nn.embedding(last_row, streams, name="last_row_streams")
            head_rows = 1
        final_hidden, _ = self.hyper_mix(
            head_streams,
            out_weights,
            out_infos,
            key_prefix="output_hc",
            inject=False,
            name="output_hc",
            rows_extent=head_rows,
        )
        lm_key = "lm_head.weight" if "lm_head.weight" in importer.checkpoint.keys else emb_key
        lm_info = importer.info(lm_key, (c.vocab_size, c.hidden_size))
        head = self.weight_at(lm_key, lm_info.shape)
        logits = self.project(
            final_hidden,
            {lm_key: head},
            {lm_key: lm_info},
            lm_key,
            name="logits",
            output_dtype="float32",
            activation_quantization=numerics.head_quantization,
        )
        token = F.nn.greedy_sample(logits, name="next_token")
        self.function("main", tuple(entry_inputs), (logits, token, *state_outputs))
