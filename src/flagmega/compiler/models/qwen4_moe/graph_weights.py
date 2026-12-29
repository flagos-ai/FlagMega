# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical weights, projection metadata, and expert banks for decoder layers."""

from __future__ import annotations

from flagmega.compiler.core.importer.blocks.ffn import expert_mlp, top_k_routes
from flagmega.compiler.models.qwen3_5.decoder import build_moe
from flagmega.compiler.models.qwen4_moe.decoder import (
    INT8_BLOCK_K,
    dense_shared_expert,
    linear,
    packed_moe,
)
from flagmega.compiler.models.qwen4_moe.profiles import (
    _HYBRID_BA_GROUP,
    _HYBRID_BF16_PROJECTIONS,
    _HYBRID_QKV_GROUP,
)
from flagmega.compiler.models.qwen4_moe.w4a16 import routed_g32
from flagmega.errors import ImporterError
from flagmega.ir import DType, F, tensor_type
from flagmega.ir.formats.block_scaled import Q8_0_RNE_F32, Q8_1_RNE_HP
from flagmega.ir.formats.quantized import BLOCK_BYTES


class _GraphWeights:
    """Physical weights, projection metadata, and expert banks for decoder layers."""

    def weight_abi(self, key, value_type):
        importer = self.importer
        info = importer.checkpoint.tensor_info(key)
        shape = tuple(dim.fixed_value for dim in value_type.shape)
        if info.shape != shape or (not importer.gguf and info.dtype != value_type.dtype):
            raise ImporterError(f"Qwen4 tensor {key!r} requires {value_type.dtype.value}{shape}; "
                                f"got {info.dtype.value}{info.shape}.")
        encoding = info.quant_type
        if encoding is not None:
            if encoding not in BLOCK_BYTES or info.physical_shape is None:
                raise ImporterError(f"Qwen4 tensor {key!r} has unsupported packed storage {encoding}.")
            value_type = tensor_type(DType.UINT8, info.physical_shape)
            if importer.pack_q4_0x8 and encoding == "Q4_0":
                encoding = "Q4_0X8"
        else:
            value_type = tensor_type(info.dtype, info.shape)
        return value_type, encoding

    def _gguf_encoding_metadata(self, encoding):
        if encoding is None:
            return {}
        metadata = {"gguf_encoding": encoding}
        activation = {"Q8_0": Q8_0_RNE_F32, "Q4_K": Q8_1_RNE_HP}.get(encoding)
        if activation is not None and self.importer.gguf_q8_0_rne_f32:
            metadata["gguf_activation_quantization"] = activation
        return metadata

    def weight_at(self, key, value_type, *, group=None, fp32_gemv=False):
        importer = self.importer
        value_type, encoding = self.weight_abi(key, value_type)
        info = importer.checkpoint.tensor_info(key)
        metadata = {} if group is None else {"rdata_group": group}
        metadata.update(self._gguf_encoding_metadata(encoding))
        if fp32_gemv:
            metadata["bf16_weight_fp32_gemv"] = True
        if encoding == "Q4_0X8":
            source = self.weight(key, value_type, key=key, source=info.source, id="w_" + key.replace(".", "_"),
                                 metadata={"gguf_encoding": "Q4_0"})
            return F.tensors.repack(
                source, transform="q4_0x8", name=f"{key}.q4_0x8", metadata=metadata)
        return self.weight(key, value_type, key=key, source=info.source, id="w_" + key.replace(".", "_"),
                           metadata=metadata)

    def projection_at(self, key, value_type, *, name, group=None):
        importer = self.importer
        if not importer.pack_projection(name, value_type):
            return self.weight_at(key, value_type, group=group, fp32_gemv=(
                importer.hybrid_q6k_q8 and name in _HYBRID_BF16_PROJECTIONS
            ))
        source = self.weight_at(key, value_type)
        if importer.q6_k_projection(name):
            metadata = {"gguf_encoding": "Q6_K"}
            if group is not None:
                metadata["rdata_group"] = {**group, "sources_by_position": True}
            return F.tensors.repack(source, transform="q6_k", name=f"{key}.q6_k", metadata=metadata)
        if importer.nvfp4_projection(name, value_type):
            packed = F.tensors.repack(source, transform="nvfp4")
        else:
            head = name == "lm_head.weight"
            rounding = "default"
            if importer.hybrid_q6k_q8:
                rounding = "ggml_q8_0" if head else "hc8"
            bit_planes = self._screen_head_mode if head else False
            packed = F.tensors.repack(source, transform="int8", options={
                "block_k": 32 if importer.hybrid_q6k_q8 else INT8_BLOCK_K,
                "scale_dtype": importer.int8_scale_dtype, "rounding": rounding,
                "bit_planes": bit_planes,
            })
        fields = []
        for i, component in enumerate(("codes", "scales")):
            metadata = None if group is None else {"rdata_group": {
                **group, "name": f"{group['name']}.{component}", "sources_by_position": True,
            }}
            if i == 0 and name == "lm_head.weight" and self._screen_head_mode == "dp4a_3_3_2":
                metadata = {**(metadata or {}), "bit_planes": "dp4a_3_3_2"}
            fields.append(F.tensors.get_item(packed, i, name=f"{key}.{component}", metadata=metadata))
        return tuple(fields)
    @staticmethod
    def _mlp_weight(key):
        return key.startswith("mlp.")

    def _modelopt_expert_weights(self, layer_prefix):
        checkpoint = self.importer.checkpoint
        config = self.config

        def weight(key):
            info = checkpoint.tensor_info(key)
            return self.weight(key, info.storage_type, key=key, source=info.source,
                               id="w_" + key.replace(".", "_"))

        def bank(part, rows, width):
            projections = [f"{layer_prefix}mlp.experts.{expert}.{part}_proj."
                           for expert in range(config.num_experts)]

            def stack(suffix, shape):
                return F.tensors.concat(*(
                    F.tensors.reshape(weight(stem + suffix), (1, *shape)) for stem in projections
                ), axis=0)

            return F.tensors.quantize(
                stack("weight", (rows, width // 2)),
                stack("weight_scale", (rows, width // 16)),
                stack("weight_scale_2", (1, 1)),
                encoding="nvfp4", logical_dtype="bfloat16", logical_width=width, scale_block=(1, 16),
            )

        return {
            "mlp.experts.gate_proj": bank("gate", config.intermediate_size, config.hidden_size),
            "mlp.experts.up_proj": bank("up", config.intermediate_size, config.hidden_size),
            "mlp.experts.down_proj": bank("down", config.hidden_size, config.intermediate_size),
        }

    def _modelopt_mlp_delta(self, mixed, weights, *, prefix, shared=None):
        if shared is None:
            shared_gate = F.math.sigmoid(linear(mixed, weights["mlp.shared_expert_gate.weight"]))
            shared = dense_shared_expert(mixed, weights, shared_gate, prefix=prefix)
        logits = linear(mixed, weights["mlp.gate.weight"], output_dtype="float32")
        scores, ids = top_k_routes(logits, self.config.num_experts_per_tok)
        routed = expert_mlp(
            mixed, ids, scores, *(weights[f"mlp.experts.{part}_proj"] for part in ("gate", "up", "down")),
        )
        return F.math.add(shared, F.tensors.cast(routed, shared.type.dtype))

    def _inline_experts(self, mixed, weights, native_types, name):
        c = self.config
        if self.importer.w4a16:
            return routed_g32(mixed, weights, c, prefix=name)
        if native_types is not None:
            return packed_moe(mixed, weights, c, prefix=name, routed_bank=self.importer.gguf_routed_bank)
        return build_moe(mixed, weights, c, prefix=name, build_shared_expert=dense_shared_expert,
                         router_output_dtype="float32")
    def _layer_decoder_and_weights(self, decoders, kind, layer_prefix, ordinal, layer, rotary, *, deferred=False):
        importer = self.importer
        if importer.gguf:
            layout = importer.gguf_layer_types(kind, layer_prefix)
            native = {key: self.weight_abi(layer_prefix + key, type_) for key, type_ in layout.items()}
            signature = (kind, deferred, tuple(native.items()))
            if signature not in decoders:
                decoders[signature] = self.decoder(kind, rotary, native_types=native,
                                                   suffix=f"_gguf_{layer}", deferred=deferred)
            decoder, weight_keys, result_types = decoders[signature]
            weights = {key: self.weight_at(layer_prefix + key, type_) for key, type_ in layout.items()}
            return decoder, weight_keys, result_types, weights
        signature = (kind, deferred)
        if signature not in decoders:
            decoders[signature] = self.decoder(kind, rotary, deferred=deferred)
        decoder, weight_keys, result_types = decoders[signature]
        return decoder, weight_keys, result_types, self.dense_layer_weights(kind, layer_prefix, ordinal, layer)
    def _build_modelopt_mlp_layer(self, mixed, mlp_weights, shared=None):
        name = "mlp_layer"
        params = []

        def parameter(key, source_type, metadata=None):
            value = self.input(
                key, source_type, id=f"{name}_{key.replace('.', '_')}",
                metadata={"function_parameter": name, **(metadata or {})},
            )
            params.append(value)
            return value

        mixed_param = parameter("mixed", mixed.type)
        shared_param = None if shared is None else parameter("shared", shared.type)
        formals = {}
        weight_keys = tuple(mlp_weights)
        arg_specs = []
        for key in weight_keys:
            weight = mlp_weights[key]
            if not isinstance(weight, tuple) and getattr(weight, "op", None) == "tensors.quantize":
                nodes_by_id = {n.id: n for n in self.builder._nodes}
                raw_nodes = tuple(nodes_by_id[inp] for inp in weight.inputs)
                local_raw = tuple(
                    parameter(f"{key}_q{index}", part.type)
                    for index, part in enumerate(raw_nodes)
                )
                formals[key] = F.tensors.quantize(*local_raw, **dict(weight.attrs))
                arg_specs.append((key, "quantize"))
                continue
            parts = weight if isinstance(weight, tuple) else (weight,)
            local = tuple(
                parameter(
                    f"{key}_{index}" if len(parts) > 1 else key,
                    part.type,
                    {field: part.metadata[field] for field in ("gguf_encoding", "bf16_weight_fp32_gemv")
                     if field in part.metadata},
                )
                for index, part in enumerate(parts)
            )
            formals[key] = local if isinstance(weight, tuple) else local[0]
            arg_specs.append((key, "direct"))
        result = self._modelopt_mlp_delta(mixed_param, formals, prefix=name, shared=shared_param)
        self.function(
            name, params, (result,),
            attrs={"calling_convention": "device", "noinline": True, "reusable": True},
        )
        return name, tuple(arg_specs), result.type

    def _layer_mlp(self, fields, weights, layer):
        importer = self.importer
        if not importer.expert_bank:
            streams, *states = fields
            return streams, (), states
        streams, mixed, injection, *rest = fields
        shared, states = (None, rest) if importer.int8_fp32_streams else (rest[0], rest[1:])
        mlp_weights = {key: weight for key, weight in weights.items() if self._mlp_weight(key)}
        spec = getattr(self, "_mlp_layer_spec", None)
        if spec is None:
            spec = self._build_modelopt_mlp_layer(mixed, mlp_weights, shared=shared)
            self._mlp_layer_spec = spec
        callee, arg_specs, result_type = spec
        mlp_args = [mixed] if shared is None else [mixed, shared]
        for key, mode in arg_specs:
            weight = mlp_weights[key]
            if mode == "quantize":
                nodes_by_id = {n.id: n for n in self.builder._nodes}
                mlp_args.extend(nodes_by_id[inp] for inp in weight.inputs)
            else:
                mlp_args.extend(weight if isinstance(weight, tuple) else (weight,))
        delta = F.builtin.call(
            *mlp_args, callee=callee, result_type=result_type,
            name=f"layer_{layer}_mlp", metadata={"layer_index": layer},
        )
        return streams, (delta, injection), states

    def dense_layer_weights(self, kind, layer_prefix, ordinal, layer):
        importer = self.importer
        c = self.config
        groups = importer.int8_projection_groups(kind)
        fused_members = {member for _, members in groups for member in members}
        weights = {
            key: self.projection_at(layer_prefix + key, type_, name=key,
                                    group=None if key in fused_members else {
                                        "name": f"decoder.{kind}.{key}", "index": ordinal,
                                        "count": importer.counts[kind],
                                    })
            for key, type_ in c.weight_types(kind).items()
            if not importer.expert_bank or not key.startswith("mlp.experts.")
        }
        for key, members in groups:
            fields = tuple(weights.pop(member) for member in members)
            if importer.hybrid_q6k_q8 and key == _HYBRID_BA_GROUP[0]:
                weights[key] = F.tensors.concat(*fields, axis=0, name=layer_prefix + key, metadata={
                    "bf16_weight_fp32_gemv": True,
                    "rdata_group": {"name": f"decoder.{kind}.{key}", "index": ordinal,
                                    "count": importer.counts[kind], "sources_by_position": True},
                })
                continue
            q6_k = importer.q6_k_projection(key)
            if q6_k:
                fields = tuple((field,) for field in fields)
            if importer.int8_fp32_streams and key in ("self_attn.qkv_index_proj.weight", _HYBRID_QKV_GROUP[0]):
                query_gate, *remaining = fields
                by_component = []
                for tensor in query_gate:
                    width = tensor.type.shape[-1].fixed_value
                    grouped = F.tensors.reshape(tensor, (c.num_attention_heads, 2, c.head_dim, width))
                    by_component.append(tuple(
                        F.tensors.reshape(F.tensors.slice(grouped, starts=(i,), ends=(i + 1,), axes=(1,)),
                                          (c.query_size, width))
                        for i in (0, 1)))
                fields = (*zip(*by_component, strict=True), *remaining)
            components = ("q6_k",) if q6_k else ("codes", "scales")
            packed = tuple(
                F.tensors.concat(*operands, axis=0, name=f"{layer_prefix}{key}.{component}", metadata={
                    "rdata_group": {"name": f"decoder.{kind}.{key}.{component}", "index": ordinal,
                                    "count": importer.counts[kind], "sources_by_position": True},
                    **({"gguf_encoding": "Q6_K"} if q6_k else {}),
                })
                for component, operands in zip(components, zip(*fields, strict=True), strict=True)
            )
            weights[key] = packed[0] if q6_k else packed
        if not importer.expert_bank:
            packed = weights.pop("mlp.experts.gate_up_proj")
            width = c.intermediate_size
            for part, start in (("gate", 0), ("up", width)):
                weights[f"mlp.experts.{part}_proj"] = F.tensors.slice(
                    packed, starts=(start,), ends=(start + width,), axes=(1,),
                    name=f"layer_{layer}_{part}_bank")
        if kind == "full_attention" and not importer.pack_dense:
            q_gate = F.tensors.reshape(weights["self_attn.q_proj.weight"],
                                       (c.num_attention_heads, 2, c.head_dim, c.hidden_size))
            for offset, part in enumerate(("q", "gate")):
                rows = F.tensors.slice(q_gate, starts=(offset,), ends=(offset + 1,), axes=(1,))
                weights[f"self_attn.{part}_proj.weight"] = F.tensors.reshape(
                    rows, (c.query_size, c.hidden_size))
            index_qk = weights.pop("self_attn.indexer.index_qk_proj.weight")
            split = c.indexer_n_heads * c.indexer_head_dim
            for part, start, end in (("q", 0, split), ("k", split, None)):
                weights[f"self_attn.indexer.{part}_proj.weight"] = F.tensors.slice(
                    index_qk, starts=(start,), ends=(end,), axes=(0,))
        if importer.expert_bank:
            weights.update(self._modelopt_expert_weights(layer_prefix))
        return weights
