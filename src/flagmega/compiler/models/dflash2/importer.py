# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generic DFlash2 drafter importer producing verified commit & draft IRModules."""

from __future__ import annotations

import os
from pathlib import Path

from flagmega.compiler.core.importer.blocks.attention import apply_rotary, build_rotary_embedding
from flagmega.compiler.core.importer.blocks.norm import rms_norm
from flagmega.compiler.core.importer.core.checkpoint import Checkpoint, checkpoint_from_path
from flagmega.compiler.core.importer.core.source import attach_import_source_locations
from flagmega.compiler.models.dflash2.blocks import build_dflash2_layer, build_draft_rms_norm
from flagmega.compiler.models.dflash2.config import DFlash2Config
from flagmega.errors import ImporterError
from flagmega.ir import (
    DType,
    F,
    IRBuilder,
    IRModule,
    dim,
    tensor_type,
    verify_module,
)
from flagmega.ir.functional import construction_scope


class DFlash2Importer:
    """Import any ``DFlash2DraftModel`` checkpoint into standard FlagMega High-Level IR.

    A DFlash2 drafter consists of two compiled programs sharing the same checkpoint:
    1. ``import_commit_module()``: projects target hidden-state taps into per-layer
       RoPE-encoded prefix KV rows for the sliding-window draft ring.
    2. ``import_draft_module()``: executes the non-causal/causal draft block over
       ``block_size`` token embeddings attending to the dynamic prefix KV cache,
       producing final normalized hidden states (and optional selector projection).
    """

    def __init__(
        self,
        checkpoint: Checkpoint | str | Path,
        *,
        revision: str | None = None,
        max_commit_tokens: int | None = None,
        projection_quantization: str | None = None,
    ) -> None:
        self.checkpoint = (
            checkpoint_from_path(checkpoint)
            if isinstance(checkpoint, (str, Path))
            else checkpoint
        )
        self.revision = revision
        self.config = DFlash2Config.from_checkpoint_config(self.checkpoint.config)
        self.max_commit_tokens = (
            self.config.sliding_window if max_commit_tokens is None else int(max_commit_tokens)
        )
        if self.max_commit_tokens <= 0:
            raise ImporterError("max_commit_tokens must be positive.")
        self.projection_quantization = projection_quantization
        if self.config.draft_variant == "dspark" and self.projection_quantization is None:
            self.projection_quantization = os.environ.get("FLAGMEGA_DFLASH2_PROJECTION_QUANTIZATION")
        self.model_prefix = self._discover_prefix(self.checkpoint.keys)
        self.has_selector = self._has_linear_key("candidate_selector.hidden_projection.weight")

    @property
    def architecture(self) -> str:
        return "Qwen3DSparkModel" if self.config.draft_variant == "dspark" else "DFlash2DraftModel"

    @staticmethod
    def _discover_prefix(keys: set[str]) -> str:
        for prefix in ("", "model."):
            has_fc = f"{prefix}fc.weight" in keys or f"{prefix}fc.weight.codes" in keys
            has_q = (
                f"{prefix}layers.0.self_attn.q_proj.weight" in keys
                or f"{prefix}layers.0.self_attn.q_proj.weight.codes" in keys
            )
            if has_fc and has_q:
                return prefix
        raise ImporterError(
            "Checkpoint is missing required DFlash2 weights (fc.weight, layers.0.self_attn.q_proj.weight)."
        )

    def _key(self, suffix: str) -> str:
        return f"{self.model_prefix}{suffix}"

    def _has_key(self, suffix: str) -> bool:
        return self._key(suffix) in self.checkpoint.keys

    def _has_linear_key(self, suffix: str) -> bool:
        return self._has_key(suffix) or (self._has_key(f"{suffix}.codes") and self._has_key(f"{suffix}.scales"))

    def _weight(self, builder: IRBuilder, node_id: str, suffix: str, expected_shape: tuple[int, ...],
                dtype: DType = DType.BFLOAT16):
        key = self._key(suffix)
        info = self.checkpoint.tensor_info(key)
        if tuple(info.shape) != expected_shape:
            raise ImporterError(
                f"DFlash2 weight {key!r} expects shape {expected_shape}, got {tuple(info.shape)}."
            )
        return builder.weight(
            node_id,
            tensor_type(dtype, expected_shape),
            source=info.source,
            key=key,
            id=node_id,
        )

    def _linear_weight(self, builder: IRBuilder, node_id: str, suffix: str, expected_shape: tuple[int, ...]):
        """Bind a dense, pre-encoded Q8_0, or offline NVFP4 projection."""
        if self._has_key(f"{suffix}.codes") and self._has_key(f"{suffix}.scales"):
            rows, width = expected_shape
            if width % 32 != 0:
                raise ImporterError(f"q8_0 weight {suffix!r} requires K % 32 == 0, got {width}.")
            codes = self._weight(builder, f"{node_id}_codes", f"{suffix}.codes", (rows, width), dtype=DType.UINT8)
            scales = self._weight(
                builder, f"{node_id}_scales", f"{suffix}.scales", (rows, width // 32), dtype=DType.FLOAT16,
            )
            with construction_scope(builder):
                return self._q8_projection(node_id, width, codes, scales)
        if self.projection_quantization == "nvfp4":
            weight = self._weight(builder, f"{node_id}_dense", suffix, expected_shape)
            with construction_scope(builder):
                return self._nvfp4_projection(node_id, expected_shape[-1], weight)
        return self._weight(builder, node_id, suffix, expected_shape)

    @staticmethod
    def _q8_projection(node_id, width, codes, scales):
        return F.tensors.quantize(
            codes, scales, encoding="q8_0", logical_dtype=DType.BFLOAT16,
            logical_width=width, scale_block=(1, 32), name=node_id,
        )

    @staticmethod
    def _nvfp4_projection(node_id, width, weight):
        packed = F.tensors.repack(weight, transform="nvfp4", options={"scale_policy": "mse"})
        codes, scales = F.tensors.get_items(packed, 0, 1, name_prefix=f"{node_id}_packed")
        return DFlash2Importer._nvfp4_quantized(node_id, width, codes, scales)

    @staticmethod
    def _nvfp4_quantized(node_id, width, codes, scales):
        return F.tensors.quantize(
            codes, scales, encoding="nvfp4", logical_dtype=DType.BFLOAT16,
            logical_width=width, scale_block=(1, 16), name=node_id,
        )

    def _packed_projection(self, node_id, dense):
        # The repack op takes a raw weight source. NVFP4 blocks are
        # row-local, so concatenating the packed rows is equivalent.
        fields = [
            F.tensors.get_items(F.tensors.repack(weight, transform="nvfp4", options={"scale_policy": "mse"}), 0, 1)
            for weight in dense
        ]
        codes, scales = (F.tensors.concat(*part, axis=0) for part in zip(*fields, strict=True))
        return self._nvfp4_quantized(node_id, self.config.hidden_size, codes, scales)

    def _add_projections(self, builder, weights, idx, prefix, fused, parts):
        """Concatenate immutable weight rows before the shared activation projection."""
        width = self.config.hidden_size
        names = [(name, f"{prefix}{section}.{name}.weight", rows) for name, section, rows in parts]
        encoded = any(self._has_key(f"{key}.codes") and self._has_key(f"{key}.scales") for _, key, _ in names)
        # Separate Q8 gate/up projections allow the paired SwiGLU lowering.
        if self.config.draft_variant != "dspark" or encoded:
            for name, key, rows in names:
                weights[name] = self._linear_weight(builder, f"l{idx}_{name}_w", key, (rows, width))
            return

        node_id = f"l{idx}_{fused}_w"
        with construction_scope(builder):
            dense = [self._weight(builder, f"l{idx}_{name}_w", key, (rows, width)) for name, key, rows in names]
            if self.projection_quantization == "nvfp4":
                weights[fused] = self._packed_projection(node_id, dense)
            else:
                weights[fused] = F.tensors.concat(*dense, axis=0, name=node_id)

    def _commit_projections(self, builder, hidden):
        config = self.config
        parts = tuple(
            (f"l{idx}_{kind}_proj_w", f"layers.{idx}.self_attn.{kind}_proj.weight", f"l{idx}_commit_{kind}_flat")
            for idx in range(config.num_hidden_layers) for kind in ("k", "v")
        )
        shape = (config.kv_size, config.hidden_size)
        if (config.draft_variant == "dspark" and self.projection_quantization == "nvfp4"
                and len(parts) >= 2 and not any(
                    self._has_key(f"{key}.codes") and self._has_key(f"{key}.scales") for _, key, _ in parts
                )):
            with construction_scope(builder):
                dense = [self._weight(builder, name, key, shape) for name, key, _ in parts]
                weight = self._packed_projection("commit_kv_weight", dense)
                joined = F.math.matmul(
                    hidden, weight, transpose_b=True, output_data_type=DType.BFLOAT16, name="commit_kv_proj",
                )
                return tuple(
                    F.tensors.slice(joined, starts=(i * config.kv_size,), ends=((i + 1) * config.kv_size,),
                                    axes=(1,), name=output)
                    for i, (_, _, output) in enumerate(parts)
                )
        with construction_scope(builder):
            return tuple(
                F.math.matmul(hidden, self._linear_weight(builder, name, key, shape), transpose_b=True,
                              output_data_type=DType.BFLOAT16, name=output)
                for name, key, output in parts
            )

    def _base_metadata(self, role: str) -> dict[str, object]:
        meta: dict[str, object] = {
            "architecture": self.architecture,
            "model_type": "dflash2",
            "dflash2_role": role,
            "dflash2_config": self.config.to_metadata(),
            "has_selector": self.has_selector,
            "model_prefix": self.model_prefix,
            "num_layers": self.config.num_hidden_layers,
            "hidden_size": self.config.hidden_size,
            "vocab_size": self.config.vocab_size,
        }
        if self.revision is not None:
            meta["revision"] = self.revision
        checkpoint_path = getattr(self.checkpoint, "path", None)
        if checkpoint_path is not None:
            meta["checkpoint_path"] = str(checkpoint_path)
        return meta

    def import_commit_module(
        self, *, max_tokens: int | None = None, fixed_tokens: int | None = None,
    ) -> IRModule:
        """Build the High-Level IR module that projects target taps into per-layer KV."""
        config = self.config
        if fixed_tokens is not None:
            fixed = int(fixed_tokens)
            if fixed <= 0:
                raise ImporterError("fixed_tokens must be positive.")
            tokens: object = fixed
            limit = fixed
        else:
            limit = self.max_commit_tokens if max_tokens is None else int(max_tokens)
            if limit <= 0:
                raise ImporterError("max_tokens must be positive.")
            tokens = dim("tokens", 1, limit)
        builder = IRBuilder(
            dialect="high_level",
            stage="imported",
            metadata={
                **self._base_metadata("commit"),
                "max_commit_tokens": limit,
                **({"dflash2_fixed_commit_tokens": limit} if fixed_tokens is not None else {}),
            },
        )
        taps = builder.var("taps", tensor_type(DType.BFLOAT16, (tokens, config.tap_width)), id="taps")
        positions = builder.var("positions", tensor_type(DType.INT32, (tokens,)), id="positions")

        fc_w = self._linear_weight(builder, "fc_weight", "fc.weight", (config.hidden_size, config.tap_width))
        hidden_norm_w = self._weight(builder, "hidden_norm_weight", "hidden_norm.weight", (config.hidden_size,))

        with construction_scope(builder):
            projected = F.math.matmul(
                taps, fc_w, transpose_b=True,
                output_data_type=DType.BFLOAT16, name="fc_proj",
            )
        hidden = rms_norm(
            builder, projected, hidden_norm_w,
            tensor_type(DType.BFLOAT16, (tokens, config.hidden_size)),
            epsilon=config.rms_norm_eps, name="hidden_norm",
        )
        cosine, sine = build_rotary_embedding(
            builder, prefix="commit", value=positions, positions=positions, config=config,
        )

        projections = self._commit_projections(builder, hidden)
        outputs = []
        for idx, (k_flat, v_flat) in enumerate(zip(projections[::2], projections[1::2], strict=True)):
            prefix = f"layers.{idx}."
            with construction_scope(builder):
                k = F.tensors.reshape(
                    k_flat, (tokens, config.num_key_value_heads, config.head_dim),
                    name=f"l{idx}_commit_k",
                )
                v = F.tensors.reshape(
                    v_flat, (tokens, config.num_key_value_heads, config.head_dim),
                    name=f"l{idx}_commit_v",
                )
            if self._has_key(f"{prefix}self_attn.k_norm.weight"):
                k_norm_w = self._weight(
                    builder, f"l{idx}_k_norm_w", f"{prefix}self_attn.k_norm.weight", (config.head_dim,),
                )
                k = rms_norm(
                    builder, k, k_norm_w, k.type,
                    epsilon=config.rms_norm_eps, name=f"l{idx}_commit_k_norm",
                )
            with construction_scope(builder):
                k = apply_rotary(k, cosine, sine, name=f"l{idx}_commit_k_rope")
            outputs.extend((k, v))

        builder.function("main", [taps, positions], outputs)
        module = builder.build(entry="main")
        attach_import_source_locations(
            module, architecture=self.architecture, revision=self.revision or self.config.draft_variant,
        )
        verify_module(module, expected_dialect="high_level", expected_stage="imported")
        return module

    def _add_conv_weights(self, builder, weights, idx, prefix):
        config = self.config
        for name, checkpoint_name in (("attn", "attention_conv"), ("mlp", "mlp_conv")):
            weights[f"{name}_conv_proj"] = self._weight(
                builder, f"l{idx}_{name}_conv_proj_w", f"{prefix}{checkpoint_name}.kernel_projection.weight",
                (config.conv_proj_rows, config.hidden_size),
            )
            weights[f"{name}_conv_base"] = self._weight(
                builder, f"l{idx}_{name}_conv_base_w", f"{prefix}{checkpoint_name}.base_kernel",
                (2, config.conv_kernel_size, config.hidden_size),
            )

    def import_draft_module(self) -> IRModule:
        """Build the High-Level IR module that runs the DFlash2 draft block."""
        config = self.config
        seq_len = config.block_size
        builder = IRBuilder(
            dialect="high_level",
            stage="imported",
            metadata={**self._base_metadata("draft"), "dflash2_ring_abi": True},
        )
        block_embeds = builder.var(
            "block_embeds", tensor_type(DType.BFLOAT16, (seq_len, config.hidden_size)), id="block_embeds",
        )
        positions = builder.var("positions", tensor_type(DType.INT32, (seq_len,)), id="positions")
        prefix_bounds = builder.var("prefix_bounds", tensor_type(DType.INT32, (2,)), id="prefix_bounds")
        prefix_kv_type = tensor_type(
            DType.BFLOAT16, (config.sliding_window, config.num_key_value_heads, config.head_dim),
        )
        prefix_ks = [
            builder.var(f"prefix_k_{idx}", prefix_kv_type, id=f"prefix_k_{idx}")
            for idx in range(config.num_hidden_layers)
        ]
        prefix_vs = [
            builder.var(f"prefix_v_{idx}", prefix_kv_type, id=f"prefix_v_{idx}")
            for idx in range(config.num_hidden_layers)
        ]

        cosine, sine = build_rotary_embedding(
            builder, prefix="draft", value=block_embeds, positions=positions, config=config,
        )

        residual = block_embeds
        for idx in range(config.num_hidden_layers):
            prefix = f"layers.{idx}."
            weights = {
                "attn_norm": self._weight(
                    builder, f"l{idx}_attn_norm_w", f"{prefix}input_layernorm.weight", (config.hidden_size,),
                ),
                "mlp_norm": self._weight(
                    builder, f"l{idx}_mlp_norm_w", f"{prefix}post_attention_layernorm.weight", (config.hidden_size,),
                ),
                "o_proj": self._linear_weight(
                    builder, f"l{idx}_o_proj_w", f"{prefix}self_attn.o_proj.weight",
                    (config.hidden_size, config.query_size),
                ),
                "down_proj": self._linear_weight(
                    builder, f"l{idx}_down_proj_w", f"{prefix}mlp.down_proj.weight",
                    (config.hidden_size, config.intermediate_size),
                ),
            }
            self._add_projections(builder, weights, idx, prefix, "qkv_proj", (
                ("q_proj", "self_attn", config.query_size),
                ("k_proj", "self_attn", config.kv_size),
                ("v_proj", "self_attn", config.kv_size),
            ))
            self._add_projections(builder, weights, idx, prefix, "gate_up_proj", (
                ("gate_proj", "mlp", config.intermediate_size),
                ("up_proj", "mlp", config.intermediate_size),
            ))
            if config.conv_kernel_size:
                self._add_conv_weights(builder, weights, idx, prefix)
            if self._has_key(f"{prefix}self_attn.q_norm.weight"):
                weights["q_norm"] = self._weight(
                    builder, f"l{idx}_q_norm_w", f"{prefix}self_attn.q_norm.weight", (config.head_dim,),
                )
            if self._has_key(f"{prefix}self_attn.k_norm.weight"):
                weights["k_norm"] = self._weight(
                    builder, f"l{idx}_k_norm_w", f"{prefix}self_attn.k_norm.weight", (config.head_dim,),
                )
            residual = build_dflash2_layer(
                builder,
                residual,
                prefix_k=prefix_ks[idx],
                prefix_v=prefix_vs[idx],
                prefix_bounds=prefix_bounds,
                cosine=cosine,
                sine=sine,
                weights=weights,
                config=config,
                layer_index=idx,
            )

        if not config.sample_from_anchor:
            with construction_scope(builder):
                residual = F.tensors.slice(
                    residual, starts=(1,), ends=(seq_len,), axes=(0,), name="draft_tail",
                )
        final_norm_w = self._weight(builder, "final_norm_w", "norm.weight", (config.hidden_size,))
        hidden = build_draft_rms_norm(builder, residual, final_norm_w, config, name="final_norm")
        if config.output_multiplier != 1.0:
            with construction_scope(builder):
                hidden_fp32 = F.tensors.cast(hidden, DType.FLOAT32)
                scaled = F.math.scale(hidden_fp32, scale=config.output_multiplier)
                hidden = F.tensors.cast(scaled, DType.BFLOAT16, name="scaled_hidden")

        parameters = [block_embeds, positions, prefix_bounds, *prefix_ks, *prefix_vs]
        if self.has_selector and config.selector_rank > 0:
            sel_w = self._linear_weight(
                builder, "selector_hidden_w", "candidate_selector.hidden_projection.weight",
                (config.selector_rank, config.hidden_size),
            )
            with construction_scope(builder):
                sel_hidden = F.math.matmul(
                    hidden, sel_w, transpose_b=True,
                    output_data_type=DType.BFLOAT16, name="selector_hidden",
                )
            builder.function("main", parameters, [hidden, sel_hidden])
        else:
            builder.function("main", parameters, [hidden])

        module = builder.build(entry="main")
        attach_import_source_locations(
            module, architecture=self.architecture, revision=self.revision or self.config.draft_variant,
        )
        verify_module(module, expected_dialect="high_level", expected_stage="imported")
        return module

    def import_module(self) -> IRModule:
        """Default model entry point for ``flagmega import``: import the draft block."""
        return self.import_draft_module()
