# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pi0.5 vision-language prefix and diffusion expert step model importer."""

from __future__ import annotations

from math import sqrt

from flagmega import ir
from flagmega.compiler.core.importer.core.ragged import RaggedBatch
from flagmega.compiler.core.importer.core.source import attach_import_source_locations
from flagmega.compiler.core.importer.formats.nvfp4 import nvfp4_layout
from flagmega.errors import ImporterError

F = ir.F
MODEL_TYPE = "pi0p5_nvfp4"
PALIGEMMA = "model.paligemma_with_expert.paligemma."
VISION = PALIGEMMA + "model.vision_tower.vision_model."
LANGUAGE = PALIGEMMA + "model.language_model."
EXPERT = "model.paligemma_with_expert.gemma_expert.model."
VISION_LAYERS = 27
GEMMA_LAYERS = 18
PATCHES = 256
ACTION_TOKENS = 10
ACTION_WIDTH = 32
EXPERT_WIDTH = 1024
HEAD_WIDTH = 256
DEFAULT_PROMPT_TOKENS = 13


def identify_component(keys) -> dict[str, str]:
    keys = set(keys)
    if {
        VISION + "embeddings.patch_embedding.weight",
        EXPERT + "layers.0.self_attn.q_proj.weight",
        "model.action_in_proj.weight",
        "model.action_out_proj.weight",
    } <= keys:
        return {"model_type": MODEL_TYPE}
    return {}


def _extent(value) -> tuple[int, ...]:
    return tuple(dim.fixed_value for dim in value.type.shape)


def _slice(value, start: int, stop: int, axis: int = 0):
    return F.tensors.slice(value, starts=(start,), ends=(stop,), axes=(axis,))


def _row_add(value, bias):
    return F.math.add(value, F.tensors.broadcast_to(bias, shape=_extent(value)))


def _scalar(value, constant: float):
    return F.builtin.splat_const(value.type, constant)


def _gelu_tanh(value):
    x = F.tensors.cast(value, "float32")
    cube = F.math.mul(x, F.math.mul(x, x))
    argument = F.math.scale(
        F.math.add(x, F.math.scale(cube, scale=0.044715)),
        scale=(2.0 / 3.141592653589793) ** 0.5,
    )
    return F.tensors.cast(F.math.mul(x, F.math.sigmoid(F.math.scale(argument, scale=2.0))), value.type.dtype)


def _sdpa(query, key, value, *prefix_kv, causal: bool = False, precision: str = "default"):
    width = _extent(query)[-1]
    if prefix_kv:
        prefix_k, prefix_v = prefix_kv
        return F.nn.scaled_dot_product_attention(
            query, key, value, prefix_k, prefix_v, scale=width ** -0.5, causal=causal, precision=precision,
        )
    return F.nn.scaled_dot_product_attention(
        query, key, value, scale=width ** -0.5, causal=causal, precision=precision,
    )


class Pi0p5(ir.Module):
    """Batch-one vision/language prefix and single Euler diffusion expert step."""

    def __init__(self, source, revision, prompt_tokens: int, *, shape_bucket=None):
        metadata = {
            "model_type": MODEL_TYPE,
            "execution_mesh": 1,
            "kernel_program_kind": "ordinary",
            "prompt_tokens": prompt_tokens,
        }
        if shape_bucket is not None:
            metadata["shape_bucket"] = shape_bucket
        super().__init__(dialect="high_level", stage="imported", entry="prefix", metadata=metadata)
        self.source = source
        self.revision = revision
        self.prompt_tokens = prompt_tokens
        self.prefix_tokens = 2 * PATCHES + prompt_tokens
        self.cache_shape = (GEMMA_LAYERS, self.prefix_tokens, 1, HEAD_WIDTH)
        self._parameters: dict[str, ir.Node] = {}

    def input(self, name: str, shape: tuple[int, ...], dtype: str = "bfloat16", *, id: str | None = None):
        return super().input(name, ir.tensor_type(dtype, shape), id=id or name)

    def parameter(self, key: str):
        if key not in self._parameters:
            info = self.source.tensor_info(key)
            self._parameters[key] = self.weight(
                key, ir.tensor_type(info.dtype, info.shape), source=info.source, key=key,
            )
        return self._parameters[key]

    def linear(self, value, name: str, *, quantized: bool = True, bias: bool = False):
        key = name + ".weight"
        weight = self.parameter(key)
        if quantized:
            layout = nvfp4_layout(self.source, key)
            if layout is None:
                raise ImporterError(f"Expected a Comfy NVFP4 matrix for {key!r}.")
            n, byte_k = _extent(weight)
            logical_k = byte_k * 2
            packed = F.tensors.repack(weight, transform="swap_nibbles")
            block_scale = self.parameter(layout.block_scale)
            if layout.swizzled:
                block_scale = F.tensors.repack(
                    block_scale,
                    transform="unswizzle_block_scale",
                    options={"rows": n, "groups": logical_k // 16},
                )
            tensor_scale = F.tensors.reshape(self.parameter(layout.tensor_scale), (1, 1))
            weight = F.tensors.quantize(
                packed,
                block_scale,
                tensor_scale,
                encoding="nvfp4",
                logical_dtype=value.type.dtype.value,
                logical_width=logical_k,
                scale_block=(1, 16),
                dequant_dtype=value.type.dtype.value,
            )
        result = F.math.matmul(value, weight, transpose_b=True)
        return _row_add(result, self.parameter(name + ".bias")) if bias else result

    def vision_norm(self, value, name: str):
        return F.nn.layer_norm(
            value,
            self.parameter(name + ".weight"),
            self.parameter(name + ".bias"),
            axis=-1,
            epsilon=1e-6,
            use_mean=True,
            round_before_scale=False,
        )

    def vision_tokens(self, pixels):
        hidden = self.linear(pixels, VISION + "embeddings.patch_embedding", quantized=False, bias=True)
        position = self.parameter(VISION + "embeddings.position_embedding.weight")
        hidden = F.math.add(hidden, F.tensors.concat(position, position, axis=0))
        for i in range(VISION_LAYERS):
            layer = f"{VISION}encoder.layers.{i}."
            norm = self.vision_norm(hidden, layer + "layer_norm1")
            attn = layer + "self_attn."
            qkv = tuple(
                F.tensors.reshape(self.linear(norm, attn + part + "_proj", bias=True), (2 * PATCHES, 16, 72))
                for part in "qkv"
            )
            views = [
                _sdpa(*(_slice(x, start, start + PATCHES) for x in qkv), causal=False)
                for start in (0, PATCHES)
            ]
            attended = F.tensors.reshape(F.tensors.concat(*views, axis=0), (2 * PATCHES, 1152))
            hidden = F.math.add(hidden, self.linear(attended, attn + "out_proj", bias=True))
            norm = self.vision_norm(hidden, layer + "layer_norm2")
            up = self.linear(norm, layer + "mlp.fc1", bias=True)
            hidden = F.math.add(hidden, self.linear(_gelu_tanh(up), layer + "mlp.fc2", bias=True))
        norm = self.vision_norm(hidden, VISION + "post_layernorm")
        return self.linear(norm, PALIGEMMA + "model.multi_modal_projector.linear", bias=True)

    def gemma_projection(self, value, attn: str, part: str, rotary, *, name: str | None = None):
        rows = _extent(value)[0]
        heads = 8 if part == "q" else 1
        projected = self.linear(value, attn + part + "_proj")
        projected = F.tensors.reshape(projected, (rows, heads, HEAD_WIDTH), name=name if part == "v" else None)
        return projected if part == "v" else F.nn.rope(
            projected, rotary, interleaved=False, round_products=False, name=name,
        )

    def gemma_attention(self, norm, attn: str, rotary, k, v, *prefix_kv, precision: str = "default"):
        q = self.gemma_projection(norm, attn, "q", rotary)
        value = _sdpa(q, k, v, *prefix_kv, causal=False, precision=precision)
        return self.linear(F.tensors.reshape(value, (_extent(norm)[0], 8 * HEAD_WIDTH)), attn + "o_proj")

    def gemma_mlp(self, norm, layer: str):
        gate = _gelu_tanh(self.linear(norm, layer + "mlp.gate_proj"))
        up = self.linear(norm, layer + "mlp.up_proj")
        return self.linear(F.math.mul(gate, up), layer + "mlp.down_proj")

    def language_norm(self, value, name: str):
        weight = self.parameter(name + ".weight")
        wide = F.nn.rms_norm(
            F.tensors.cast(value, "float32"),
            F.tensors.cast(weight, "float32"),
            epsilon=1e-6,
            weight_bias=1.0,
        )
        return F.tensors.cast(wide, value.type.dtype)

    def prefix(self):
        pixels = self.input("patch_pixels", (2 * PATCHES, 588))
        ids = self.input("prompt_ids", (self.prompt_tokens,), "int32")
        rotary = self.input("rotary_cos_sin", (self.prefix_tokens, 2, HEAD_WIDTH // 2), "float32")
        words = F.nn.embedding(ids, self.parameter(PALIGEMMA + "lm_head.weight"))
        words = F.math.mul(words, _scalar(words, sqrt(2048)))
        hidden = F.tensors.concat(self.vision_tokens(pixels), words, axis=0)
        keys = []
        values = []
        for i in range(GEMMA_LAYERS):
            layer = f"{LANGUAGE}layers.{i}."
            attn = layer + "self_attn."
            norm = self.language_norm(hidden, layer + "input_layernorm")
            k = self.gemma_projection(norm, attn, "k", rotary)
            v = self.gemma_projection(norm, attn, "v", rotary)
            keys.append(F.tensors.cast(k, "float8_e4m3fn", name=f"prefix_k_{i}"))
            values.append(F.tensors.cast(v, "float8_e4m3fn", name=f"prefix_v_{i}"))
            if i == GEMMA_LAYERS - 1:
                break
            hidden = F.math.add(hidden, self.gemma_attention(norm, attn, rotary, k, v, precision="fp8"))
            norm = self.language_norm(hidden, layer + "post_attention_layernorm")
            hidden = F.math.add(hidden, self.gemma_mlp(norm, layer))
        self.function("prefix", (pixels, ids, rotary), (*keys, *values))

    @staticmethod
    def modulation(parameters, i: int):
        entry = F.tensors.reshape(_slice(parameters, i, i + 1), (3, EXPERT_WIDTH))
        return tuple(F.tensors.reshape(_slice(entry, j, j + 1), (EXPERT_WIDTH,)) for j in range(3))

    @staticmethod
    def adaptive_norm(value, scale, shift):
        wide = F.nn.rms_norm(
            F.tensors.cast(value, "float32"),
            F.tensors.cast(scale, "float32"),
            epsilon=1e-6,
            weight_bias=1.0,
        )
        return _row_add(F.tensors.cast(wide, value.type.dtype), shift)

    @staticmethod
    def gated_residual(hidden, update, gate):
        gate = F.tensors.broadcast_to(gate, shape=_extent(hidden))
        return F.math.add(hidden, F.math.mul(update, gate))

    def expert_step(self):
        x = self.input("x_t", (ACTION_TOKENS, ACTION_WIDTH), "float32")
        adarms = self.input("step_adarms", (2 * GEMMA_LAYERS + 1, 3, EXPERT_WIDTH))
        rotary = self.input(
            "rotary_cos_sin", (ACTION_TOKENS, 2, HEAD_WIDTH // 2), "float32", id="expert_rotary_cos_sin",
        )
        keys = self.input("prefix_k", self.cache_shape, "float8_e4m3fn", id="expert_prefix_k")
        values = self.input("prefix_v", self.cache_shape, "float8_e4m3fn", id="expert_prefix_v")
        hidden = self.linear(F.tensors.cast(x, "bfloat16"), "model.action_in_proj", quantized=False, bias=True)
        for i in range(GEMMA_LAYERS):
            layer = f"{EXPERT}layers.{i}."
            attn = layer + "self_attn."
            scale, shift, gate = self.modulation(adarms, 2 * i)
            norm = self.adaptive_norm(hidden, scale, shift)
            k = self.gemma_projection(norm, attn, "k", rotary)
            v = self.gemma_projection(norm, attn, "v", rotary)
            prefix_kv = tuple(
                F.tensors.cast(F.tensors.reshape(_slice(cache, i, i + 1), self.cache_shape[1:]), "bfloat16")
                for cache in (keys, values)
            )
            update = self.gemma_attention(norm, attn, rotary, k, v, *prefix_kv, precision="fp8")
            hidden = self.gated_residual(hidden, update, gate)
            scale, shift, gate = self.modulation(adarms, 2 * i + 1)
            norm = self.adaptive_norm(hidden, scale, shift)
            hidden = self.gated_residual(hidden, self.gemma_mlp(norm, layer), gate)
        scale, shift, _ = self.modulation(adarms, 2 * GEMMA_LAYERS)
        norm = self.adaptive_norm(hidden, scale, shift)
        velocity = F.tensors.cast(self.linear(norm, "model.action_out_proj", quantized=False, bias=True), "float32")
        next_action = F.math.add(x, F.math.mul(velocity, _scalar(velocity, -0.1)), name="x_next")
        self.function("expert_step", (x, adarms, rotary, keys, values), (next_action,))

    def forward(self):
        self.prefix()
        self.expert_step()

    def import_module(self):
        self._parameters.clear()
        return ir.verify_module(
            attach_import_source_locations(self.build(), architecture=MODEL_TYPE, revision=self.revision)
        )


def import_pi0p5(source, revision, *, batch: RaggedBatch):
    prompt_tokens = (
        DEFAULT_PROMPT_TOKENS
        if batch.max_batched_tokens == RaggedBatch.max_batched_tokens
        else int(batch.max_batched_tokens)
    )
    shape_bucket = RaggedBatch(prompt_tokens, 1).declaration(logits=False, sequences=False)
    return Pi0p5(source, revision, prompt_tokens, shape_bucket=shape_bucket).import_module()


def reject_layer(source, layer, revision, **options):
    raise ImporterError("Pi0.5 requires --full-model and supports prefix and expert_step entries.")


def register_importers(registry) -> None:
    from flagmega.compiler.core.importer.core.registry import (
        ModelImporterSpec,
        register_checkpoint_component_identifier,
    )

    register_checkpoint_component_identifier(identify_component)
    registry.register(ModelImporterSpec(
        MODEL_TYPE,
        frozenset({"Pi0p5ForActionPrediction"}),
        frozenset({MODEL_TYPE}),
        reject_layer,
        import_pi0p5,
    ))
