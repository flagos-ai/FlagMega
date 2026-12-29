# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 / Qwen3.8 dense, MoE, and DFlash model importer slice."""

from flagmega.compiler.core.importer.core.checkpoint import Checkpoint
from flagmega.compiler.core.importer.core.ragged import RaggedBatch
from flagmega.compiler.core.importer.core.registry import ModelImporterRegistry, ModelImporterSpec
from flagmega.compiler.core.importer.numerics import VLLM_AE10_INDUCTOR_LEVEL3
from flagmega.compiler.models.qwen3_5.common import Qwen35Layer0Importer, Qwen35LayerConfig, import_qwen3_8_layer0
from flagmega.compiler.models.qwen3_5.config import Qwen35MoeConfig
from flagmega.compiler.models.qwen3_5.dense import Qwen35DenseImporter, supports_sm120_ordinary_decode
from flagmega.compiler.models.qwen3_5.dflash import DFlashImporter, import_dflash
from flagmega.compiler.models.qwen3_5.moe import Qwen35MoeImporter
from flagmega.compiler.models.qwen3_5.mtp import Qwen35MTPImporter, import_qwen35_mtp
from flagmega.compiler.models.qwen3_5.numerics import apply_qwen35_moe_vllm_profile
from flagmega.errors import ImporterError
from flagmega.ir import IRModule


def _import_qwen35_layer(source: Checkpoint, layer: int, revision: str | None, *, batch: RaggedBatch) -> IRModule:
    if layer != 0:
        raise ImporterError("Qwen3.5/Qwen3.8 single-layer import currently supports only layer 0.")
    return Qwen35Layer0Importer(source, revision=revision, batch=batch).import_module()


def _import_qwen35_moe(
    source: Checkpoint, layer: int | None, revision: str | None, *, batch: RaggedBatch, **options,
) -> IRModule:
    from flagmega.compiler.models.ggml_decoder import (
        import_ggml_decoder_layer,
        import_ggml_decoder_model,
        is_in_place_gguf,
    )

    if is_in_place_gguf(source):
        return (
            import_ggml_decoder_model(source, revision)
            if layer is None
            else import_ggml_decoder_layer(source, layer, revision)
        )
    if source.config.get("quantization_config", {}).get("quant_method") == "gguf":
        from flagmega.compiler.models.qwen3_5.gguf import Qwen35MoeGgufImporter

        return Qwen35MoeGgufImporter(source, layer=layer, revision=revision, **options).import_module()
    return Qwen35MoeImporter(source, layer=layer, revision=revision, batch=batch, **options).import_module()


def register_importers(registry: ModelImporterRegistry) -> None:
    from flagmega.compiler.models.ggml_decoder import (
        import_ggml_decoder_layer,
        import_ggml_decoder_model,
        is_in_place_gguf,
    )

    registry.register(ModelImporterSpec(
        "dflash",
        frozenset({"DFlashForCausalLM"}),
        frozenset({"dflash"}),
        lambda source, layer, revision, **options: DFlashImporter(source).import_module(),
        lambda source, revision, **options: DFlashImporter(source).import_module(),
    ))
    registry.register(ModelImporterSpec(
        "qwen3.5",
        frozenset({"Qwen3_5ForConditionalGeneration"}),
        frozenset({"qwen3_5"}),
        lambda source, layer, revision, **options: (
            import_ggml_decoder_layer(source, layer, revision)
            if is_in_place_gguf(source)
            else _import_qwen35_layer(source, layer, revision, **options)
        ),
        lambda source, revision, **options: (
            import_ggml_decoder_model(source, revision)
            if is_in_place_gguf(source)
            else Qwen35DenseImporter(source, revision=revision, **options).import_module()
        ),
    ))
    registry.register(ModelImporterSpec(
        "qwen3.5_moe",
        frozenset({"Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoeForCausalLM"}),
        frozenset({"qwen3_5_moe", "qwen3_5_moe_text"}),
        lambda source, layer, revision, *, batch, **options: _import_qwen35_moe(
            source, layer, revision, batch=batch, **options,
        ),
        lambda source, revision, *, batch, **options: _import_qwen35_moe(
            source, None, revision, batch=batch, **options,
        ),
        numerical_profiles={VLLM_AE10_INDUCTOR_LEVEL3: apply_qwen35_moe_vllm_profile},
    ))


__all__ = [
    "DFlashImporter",
    "Qwen35DenseImporter",
    "Qwen35Layer0Importer",
    "Qwen35LayerConfig",
    "Qwen35MTPImporter",
    "Qwen35MoeConfig",
    "Qwen35MoeImporter",
    "apply_qwen35_moe_vllm_profile",
    "import_dflash",
    "import_qwen35_mtp",
    "import_qwen3_8_layer0",
    "register_importers",
    "supports_sm120_ordinary_decode",
]
