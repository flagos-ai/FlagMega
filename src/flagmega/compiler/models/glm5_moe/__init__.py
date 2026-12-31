# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash importer package."""

from flagmega.compiler.core.importer.core.registry import ModelImporterRegistry, ModelImporterSpec
from flagmega.compiler.models.glm5_moe.config import Glm5MoeConfig
from flagmega.compiler.models.glm5_moe.importer import Glm5MoeImporter, Glm5MoeModelImporter


def register_importers(registry: ModelImporterRegistry) -> None:
    registry.register(ModelImporterSpec(
        "glm5_moe",
        frozenset({"Glm5NextForConditionalGeneration"}),
        frozenset({"glm5_next_text"}),
        lambda source, layer, revision, **options: Glm5MoeImporter(
            source, layer=layer, revision=revision,
        ).import_module(),
        lambda source, revision, **options: Glm5MoeModelImporter(
            source, revision=revision,
        ).import_module(),
    ))


__all__ = ["Glm5MoeConfig", "Glm5MoeImporter", "Glm5MoeModelImporter", "register_importers"]
