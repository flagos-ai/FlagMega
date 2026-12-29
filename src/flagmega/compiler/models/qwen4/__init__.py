# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 model importer slice."""

from flagmega.compiler.core.importer.core.checkpoint import Checkpoint
from flagmega.compiler.core.importer.core.registry import ModelImporterRegistry, ModelImporterSpec
from flagmega.compiler.models.qwen4.config import Qwen4Config
from flagmega.compiler.models.qwen4.gguf import Qwen4GgufConfig, Qwen4GgufImporter
from flagmega.compiler.models.qwen4.importer import Qwen4Importer
from flagmega.compiler.models.qwen4.partition import Qwen4ExpConfig, Qwen4ExpImporter
from flagmega.errors import ImporterError
from flagmega.ir import IRModule


def _import_qwen4(source: Checkpoint, layer: int | None, revision: str | None, **options) -> IRModule:
    if layer is not None:
        raise ImporterError("Qwen4 imports the full model only; HC/PLE depend on the complete stream.")
    if source.config.get("quantization_config", {}).get("quant_method") != "gguf":
        raise ImporterError("Qwen4 currently requires a native GGUF checkpoint.")
    return Qwen4GgufImporter(source, layer=None, revision=revision, **options).import_module()


def register_importers(registry: ModelImporterRegistry) -> None:
    registry.register(ModelImporterSpec(
        "qwen4",
        frozenset({"Qwen4ForConditionalGeneration"}),
        frozenset({"qwen4"}),
        lambda source, layer, revision, *, batch, **options: _import_qwen4(source, layer, revision, **options),
        lambda source, revision, *, batch, **options: _import_qwen4(source, None, revision, **options),
    ))


__all__ = [
    "Qwen4Config",
    "Qwen4ExpConfig",
    "Qwen4ExpImporter",
    "Qwen4GgufConfig",
    "Qwen4GgufImporter",
    "Qwen4Importer",
    "register_importers",
]
