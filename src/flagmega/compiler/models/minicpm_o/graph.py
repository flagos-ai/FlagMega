# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reusable decoder attention and MoE functions with post-residual DSpark taps."""

from collections import Counter

from flagmega.compiler.core.importer.blocks.ffn import encoded_weight
from flagmega.compiler.models.minicpm_o.config import HEAD_KEY, MODEL_PREFIX, TAP_LAYERS
from flagmega.compiler.models.minicpm_o.quant import (
    ATTENTION_PROJECTIONS,
    GDN_FUSED,
    GDN_INPUTS,
    LINEAR_ATTENTION_PROJECTIONS,
    QKVG_FUSED,
    QKVG_INPUTS,
    QKVG_SCALE,
    SHARED_FUSED,
    SHARED_INPUTS,
    SHARED_SCALE,
    attention_q6k_enabled,
    bind_nvfp4,
    dequantize_nvfp4,
    linear_attn_nvfp4_enabled,
    nvfp4_types,
    nvfp4_weight,
    offline_nvfp4,
    q6_k_projection,
    q8_head,
    reciprocal,
)
from flagmega.compiler.models.qwen3_5.decoder import (
    build_full_attention,
    build_linear_attention,
    build_moe,
    linear,
    rms_norm,
)
from flagmega.errors import ImporterError
from flagmega.ir import F, Module, TupleType, effect, tensor_type
from flagmega.ir.formats.weight_storage import q6_k_weight_type

ROUTER_WEIGHT = "mlp.gate.weight"
MOE_PARTS = ("gate", "up", "down")
DEVICE_FUNCTION = {"calling_convention": "device", "noinline": True, "reusable": True}
FUSED_INPUTS = {GDN_FUSED: GDN_INPUTS, QKVG_FUSED: QKVG_INPUTS, SHARED_FUSED: SHARED_INPUTS}
SHARED_DOWN = "mlp.shared_expert.down_proj.weight"
NATIVE_PROJECTIONS = frozenset((SHARED_FUSED, SHARED_DOWN))


def _projection_types(source_types, *, attention_q6k):
    joined = {key for keys in FUSED_INPUTS.values() for key in keys}
    types = {key: storage for key, storage in source_types.items() if key not in joined}
    for key, inputs in FUSED_INPUTS.items():
        if inputs[0] in source_types:
            rows = sum(source_types[item].shape[0].fixed_value for item in inputs)
            types[key] = tensor_type("bfloat16", (rows, source_types[inputs[0]].shape[1]))
    if QKVG_FUSED in types and not attention_q6k:
        types[QKVG_SCALE] = tensor_type("float32", (types[QKVG_FUSED].shape[0],))
    types[SHARED_SCALE] = tensor_type("float32", (types[SHARED_FUSED].shape[0],))
    return types


def _slice(value, start, stop, axis=-1):
    return F.tensors.slice(value, starts=(start,), ends=(stop,), axes=(axis,))


def _shared_expert(value, weights, shared_gate, *, prefix):
    projected = linear(value, weights[SHARED_FUSED], output_dtype="float32", name=f"{prefix}_shared_gate_up")
    width = projected.type.shape[1].fixed_value // 2
    scales = F.tensors.broadcast_to(weights[SHARED_SCALE], shape=projected.type.shape)
    scaled = F.tensors.cast(F.math.mul(projected, scales), "bfloat16")
    gate, up = _slice(scaled, 0, width), _slice(scaled, width, None)
    down = linear(F.math.mul(F.math.silu(gate), up), weights[SHARED_DOWN])
    return F.math.mul(down, F.tensors.broadcast_to(shared_gate, shape=down.type.shape),
                      name=f"{prefix}_shared_experts")


class MiniCpmOGraph(Module):
    def __init__(
        self, checkpoint, config, layers, counts, tokens, gdn, paged, *,
        metadata, shared_only_moe_layers: frozenset[int] = frozenset(),
    ):
        super().__init__(dialect="high_level", stage="imported", entry="main", metadata=metadata)
        self.checkpoint = checkpoint
        self.config = config
        self.layers = layers
        self.shared_only_moe_layers = shared_only_moe_layers
        self.counts = counts
        self.tokens = tokens
        self.gdn = gdn
        self.paged = paged
        self.attention_q6k = attention_q6k_enabled()
        self.offline_nvfp4_projections = LINEAR_ATTENTION_PROJECTIONS if linear_attn_nvfp4_enabled() else frozenset()
        attention_projections = ATTENTION_PROJECTIONS | {QKVG_FUSED}
        self.native_projections = NATIVE_PROJECTIONS | self.offline_nvfp4_projections
        self.q6_k_projections = LINEAR_ATTENTION_PROJECTIONS - self.offline_nvfp4_projections
        if self.attention_q6k:
            self.q6_k_projections |= attention_projections
        else:
            self.native_projections |= attention_projections
        self.hidden_type = tensor_type("bfloat16", (tokens, config.hidden_size))

    def bind(self, key, storage):
        info = self.checkpoint.tensor_info(key)
        if info.storage_type != storage:
            raise ImporterError(f"MiniCPMO tensor {key!r} requires {storage}; got {info.storage_type}.")
        return self.weight(key, storage, key=key, source=info.source, id="w_" + key.replace(".", "_"))

    def _layer_weights(self, prefix, source_types, types, *, skip_router=False):
        def dense(key):
            return self.bind(prefix + key, source_types[key])

        def packed(key):
            shape = tuple(axis.fixed_value for axis in source_types[key].shape)
            codes, scales, global_scale = bind_nvfp4(self, prefix + key.removesuffix("weight"), shape)
            return codes, scales, reciprocal(global_scale)

        result = {}
        for key in types:
            if key.startswith("mlp.experts.") or (skip_router and key == ROUTER_WEIGHT):
                continue
            if key == GDN_FUSED:
                inputs = tuple(dense(item) for item in GDN_INPUTS)
                parts = (offline_nvfp4(*inputs) if key in self.offline_nvfp4_projections
                         else (q6_k_projection(F.tensors.concat(*inputs, axis=0)),))
            elif key == QKVG_FUSED:
                qkv = tuple(packed(item) for item in QKVG_INPUTS)
                if self.attention_q6k:
                    parts = (q6_k_projection(self._join_qkvg(*(dequantize_nvfp4(*item) for item in qkv))),)
                else:
                    components = zip(*(item[:2] for item in qkv), strict=True)
                    codes, scales = (self._join_qkvg(*component) for component in components)
                    parts = (codes, scales, F.builtin.splat_const(qkv[0][2].type, 1.0))
                    row_scales = self._join_qkvg(*(
                        F.tensors.broadcast_to(item[2], shape=(item[0].type.shape[0], 1)) for item in qkv
                    ))
                    result[prefix + QKVG_SCALE] = (F.tensors.reshape(row_scales, (row_scales.type.shape[0],)),)
            elif key == SHARED_FUSED:
                gate, up = (packed(item) for item in SHARED_INPUTS)
                parts = (*[F.tensors.concat(a, b, axis=0) for a, b in zip(gate[:2], up[:2], strict=True)],
                         F.builtin.splat_const(gate[2].type, 1.0))
                width = self.config.shared_intermediate_size
                result[prefix + SHARED_SCALE] = (F.tensors.concat(
                    *(F.tensors.broadcast_to(F.tensors.reshape(item[2], (1,)), shape=(width,)) for item in (gate, up)),
                    axis=0,
                ),)
            elif key in (SHARED_SCALE, QKVG_SCALE):
                continue
            elif key in self.offline_nvfp4_projections:
                parts = offline_nvfp4(dense(key))
            elif key in self.native_projections:
                parts = packed(key)
            elif key in ATTENTION_PROJECTIONS:
                parts = (q6_k_projection(dequantize_nvfp4(*packed(key))),)
            else:
                weight = dense(key)
                parts = (q6_k_projection(weight) if key in self.q6_k_projections else weight,)
            result[prefix + key] = parts
        return result

    def _join_qkvg(self, qg, key, value):
        c = self.config
        width = qg.type.shape[-1]
        grouped = F.tensors.reshape(qg, (c.num_attention_heads, 2, c.head_dim, width))
        query, gate = (F.tensors.reshape(_slice(grouped, part, part + 1, 1), (c.query_size, width))
                       for part in (0, 1))
        return F.tensors.concat(query, key, value, gate, axis=0)

    def _parameters(self, name):
        args = []

        def parameter(key, value_type):
            node = self.input(key, value_type, id=f"{name}_{key}", metadata={"function_parameter": name})
            args.append(node)
            return node

        return args, parameter

    def _attention(self, kind, rope_type, types):
        config = self.config
        is_linear = kind == "linear_attention"
        name = "linear_attention" if is_linear else "full_attention"
        args, param = self._parameters(name)
        hidden = param("hidden", self.hidden_type)
        state = param("state", self.gdn if is_linear else self.paged)
        layer = param("layer_id", tensor_type("int32", ()))
        if not is_linear:
            advance = param("advance", tensor_type("bool", ()))
            rope = param("rope", rope_type)
        weights = self._formal_weights(name, types, param)
        normalized = rms_norm(hidden, weights["input_layernorm.weight"], config.epsilon, name=f"{name}_norm")
        if is_linear:
            output = build_linear_attention(normalized, state, layer, weights, config, prefix=name)
        else:
            output, state = build_full_attention(normalized, state, layer, advance, rope, None, weights, config,
                                                 prefix=name, fused_projection=True)
        residual = F.math.add(hidden, output, name=f"{name}_residual")
        outputs = (residual,) if is_linear else (residual, state)
        self.function(name, args, outputs, attrs=DEVICE_FUNCTION)
        return name, outputs

    def _formal_weights(self, name, types, param):
        weights = {}
        for key, storage in types.items():
            parameter = f"{name}_{key.replace('.', '_')}"
            if key in self.native_projections:
                shape = tuple(axis.fixed_value for axis in storage.shape)
                parts = tuple(param(f"{parameter}_{index}", field) for index, field in enumerate(nvfp4_types(shape)))
                weights[key] = nvfp4_weight(parts, shape[-1])
            elif key in self.q6_k_projections:
                packed = param(parameter, q6_k_weight_type(storage))
                weights[key] = encoded_weight(packed, dtype="bfloat16", encoding="Q6_K")
            else:
                weights[key] = param(parameter, storage)
        return weights

    def _expert_shapes(self):
        c = self.config
        return ((c.intermediate_size, c.hidden_size),) * 2 + ((c.hidden_size, c.intermediate_size),)

    def _moe(self, types):
        c = self.config
        args, param = self._parameters("moe")
        hidden = param("hidden", self.hidden_type)
        weights = self._formal_weights("moe", types, param)
        for part, shape in zip(MOE_PARTS, self._expert_shapes(), strict=True):
            fields = tuple(param(f"{part}_{index}", tensor_type(field.dtype, (c.num_experts, *field.shape)))
                           for index, field in enumerate(nvfp4_types(shape)))
            weights[f"mlp.experts.{part}_proj"] = nvfp4_weight(fields, shape[-1])
        normalized = rms_norm(hidden, weights["post_attention_layernorm.weight"], c.epsilon, name="moe_norm")
        output = F.math.add(hidden, build_moe(normalized, weights, c, prefix="moe",
                                             build_shared_expert=_shared_expert), name="moe_residual")
        self.function("moe", args, (output,), attrs=DEVICE_FUNCTION)
        return output.type

    def _shared_moe(self, types):
        args, param = self._parameters("shared_moe")
        hidden = param("hidden", self.hidden_type)
        weights = self._formal_weights("shared_moe", types, param)
        normalized = rms_norm(hidden, weights["post_attention_layernorm.weight"], self.config.epsilon,
                              name="shared_moe_norm")
        shared_gate = F.math.sigmoid(linear(normalized, weights["mlp.shared_expert_gate.weight"]),
                                    name="shared_moe_shared_gate")
        shared = _shared_expert(normalized, weights, shared_gate, prefix="shared_moe")
        output = F.math.add(hidden, shared, name="shared_moe_residual")
        self.function("shared_moe", args, (output,), attrs=DEVICE_FUNCTION)
        return output.type

    def _expert_storage(self, prefix):
        experts = self.config.num_experts
        storage = []
        for part, shape in zip(MOE_PARTS, self._expert_shapes(), strict=True):
            rows, width = shape
            stems = tuple(f"{prefix}mlp.experts.{i}.{part}_proj." for i in range(experts))
            fields = [(stem + "weight_packed", stem + "weight_scale", stem + "weight_global_scale") for stem in stems]
            codes = F.tensors.concat(*(self.bind(keys[0], tensor_type("uint8", (rows, width // 2)))
                                       for keys in fields), axis=0)
            scales = F.tensors.concat(*(self.bind(keys[1], tensor_type("float8_e4m3fn", (rows, width // 16)))
                                        for keys in fields), axis=0)
            global_scales = []
            for _, _, key in fields:
                info = self.checkpoint.tensor_info(key)
                if info.dtype.value != "float32" or info.shape not in ((), (1,), (1, 1)):
                    raise ImporterError(f"MiniCPMO {key!r} must be a float32 scalar.")
                value = self.bind(key, info.storage_type)
                global_scales.append(value if info.shape == (1,) else F.tensors.reshape(value, (1,)))
            scale2 = reciprocal(F.tensors.concat(*global_scales, axis=0))
            storage.extend((
                F.tensors.reshape(codes, (experts, rows, width // 2)),
                F.tensors.reshape(F.tensors.bitcast(scales, "uint8"), (experts, rows, width // 16)),
                F.tensors.reshape(scale2, (experts, 1, 1)),
            ))
        return storage

    def forward(self):
        c = self.config
        ids = self.input("input_ids", tensor_type("int32", (self.tokens,)), id="input_ids")
        gdn = self.input("gated_delta_net_state", self.gdn, id="gdn_state")
        paged = self.input("paged_attention_state", self.paged, id="paged_state")
        hidden = self.input("token_embedding_row", self.hidden_type, id="token_embedding_row")
        params = (ids, gdn, paged, hidden)
        rope = F.nn.rotary_embedding(
            hidden, paged, head_dim=c.rotary_dim, theta=c.rope_theta, compact=True, packed=True,
            name="position_embeddings",
        )
        decoders = {}
        taps = []
        indices = Counter()
        linear_types = _projection_types(c.weight_types("linear_attention"), attention_q6k=self.attention_q6k)
        moe_types = {key: value for key, value in linear_types.items()
                     if (key.startswith("mlp.") and not key.startswith("mlp.experts."))
                     or key == "post_attention_layernorm.weight"}
        shared_moe_types = {key: storage for key, storage in moe_types.items() if key != ROUTER_WEIGHT}
        moe_result_types = {}
        if any(layer not in self.shared_only_moe_layers for layer in self.layers):
            moe_result_types["moe"] = self._moe(moe_types)
        if any(layer in self.shared_only_moe_layers for layer in self.layers):
            moe_result_types["shared_moe"] = self._shared_moe(shared_moe_types)
        for layer in self.layers:
            kind = c.layer_types[layer]
            prefix = f"{MODEL_PREFIX}layers.{layer}."
            source_types = c.weight_types(kind)
            types = _projection_types(source_types, attention_q6k=self.attention_q6k)
            attention_types = {key: storage for key, storage in types.items()
                               if key not in moe_types and not key.startswith("mlp.experts.")}
            if kind not in decoders:
                decoders[kind] = self._attention(kind, rope.type, attention_types)
            callee, outputs = decoders[kind]
            shared_only = layer in self.shared_only_moe_layers
            weights = self._layer_weights(prefix, source_types, types, skip_router=shared_only)
            ordinal = indices[kind]
            indices[kind] += 1
            layer_id = F.builtin.scalar_const(tensor_type("int32", ()), ordinal, name=f"layer_{layer}_state_id")
            is_linear = kind == "linear_attention"
            args = [hidden, gdn if is_linear else paged, layer_id]
            if not is_linear:
                advance = F.builtin.scalar_const(tensor_type("bool", ()), indices[kind] == self.counts[kind])
                args.extend((advance, rope))
            args.extend(value for key in attention_types for value in weights[prefix + key])
            resource = "gated_delta_net_state" if is_linear else "paged_attention_kv_cache"
            result_type = outputs[0].type if is_linear else TupleType(tuple(item.type for item in outputs))
            result = F.builtin.call(*args, callee=callee, result_type=result_type,
                                    effect=effect("read_write", resource), name=f"layer_{layer}_attention",
                                    metadata={"layer_index": layer, "state_layer_index": ordinal})
            if is_linear:
                hidden = result
            else:
                hidden, paged = F.tensors.get_items(result, 0, 1)
            layer_moe_types = shared_moe_types if shared_only else moe_types
            moe_weights = [value for key in layer_moe_types for value in weights[prefix + key]]
            if not shared_only:
                moe_weights.extend(self._expert_storage(prefix))
            moe_callee = "shared_moe" if shared_only else "moe"
            hidden = F.builtin.call(hidden, *moe_weights, callee=moe_callee,
                                    result_type=moe_result_types[moe_callee], name=f"layer_{layer}_output",
                                    metadata={"layer_index": layer})
            if layer in TAP_LAYERS:
                taps.append(hidden)

        self._finish(params, hidden, gdn, paged, taps)

    def _finish(self, params, hidden, gdn, paged, taps):
        c = self.config
        norm = self.bind(MODEL_PREFIX + "norm.weight", tensor_type("bfloat16", (c.hidden_size,)))
        normalized = F.tensors.cast(rms_norm(hidden, norm, c.epsilon, name="final_norm"), "float32",
                                    name="head_hidden")
        last = F.tensors.slice(normalized, starts=(-1,), ends=(None,), axes=(0,), name="last_hidden")
        head = q8_head(self.bind(HEAD_KEY, tensor_type("bfloat16", (c.vocab_size, c.hidden_size))), HEAD_KEY,
                       c.hidden_size)
        logits = linear(last, head, output_dtype="float32", name="logits")
        token = F.nn.greedy_sample(logits, name="next_token")
        tap = F.tensors.concat(*(taps or [hidden]), axis=1, name="dflash_taps",
                               metadata={"speculative_hidden_tap": True})
        self.function("main", params, (logits, token, gdn, paged, tap, normalized))
