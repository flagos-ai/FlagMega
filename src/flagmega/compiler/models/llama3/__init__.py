# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Llama-3 model importer slice."""

from flagmega.compiler.core.importer.core.registry import ModelImporterRegistry, ModelImporterSpec
from flagmega.compiler.core.importer.numerics import VLLM_INDUCTOR_LEVEL3
from flagmega.compiler.models.llama3.importer import Llama3LayerImporter, Llama3ModelImporter
from flagmega.compiler.models.llama3.numerics import apply_llama3_vllm_profile


def register_importers(registry: ModelImporterRegistry) -> None:
    registry.register(ModelImporterSpec(
        "llama3",
        frozenset({"LlamaForCausalLM"}),
        frozenset({"llama"}),
        lambda source, layer, revision, **options: Llama3LayerImporter(
            source, layer=layer, revision=revision, **options,
        ).import_module(),
        lambda source, revision, **options: Llama3ModelImporter(
            source, revision=revision, **options,
        ).import_module(),
        numerical_profiles={VLLM_INDUCTOR_LEVEL3: apply_llama3_vllm_profile},
    ))


__all__ = ["Llama3LayerImporter", "Llama3ModelImporter", "apply_llama3_vllm_profile", "register_importers"]
