# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen3 model importer slice."""

from flagmega.compiler.core.importer.core.registry import ModelImporterRegistry, ModelImporterSpec
from flagmega.compiler.core.importer.numerics import VLLM_INDUCTOR_LEVEL3
from flagmega.compiler.models.qwen3.importer import (
    Qwen3LayerConfig,
    Qwen3LayerImporter,
    Qwen3ModelImporter,
    import_qwen3_layer,
    import_qwen3_model,
)
from flagmega.compiler.models.qwen3.numerics import apply_qwen3_vllm_profile


def register_importers(registry: ModelImporterRegistry) -> None:
    from flagmega.compiler.models.ggml_decoder import (
        import_ggml_decoder_layer,
        import_ggml_decoder_model,
        is_in_place_gguf,
    )

    registry.register(ModelImporterSpec(
        "qwen3",
        frozenset({"Qwen3ForCausalLM"}),
        frozenset({"qwen3"}),
        lambda source, layer, revision, **options: (
            import_ggml_decoder_layer(source, layer, revision)
            if is_in_place_gguf(source)
            else Qwen3LayerImporter(source, layer=layer, revision=revision, **options).import_module()
        ),
        lambda source, revision, **options: (
            import_ggml_decoder_model(source, revision)
            if is_in_place_gguf(source)
            else Qwen3ModelImporter(source, revision=revision, **options).import_module()
        ),
        numerical_profiles={VLLM_INDUCTOR_LEVEL3: apply_qwen3_vllm_profile},
    ))


__all__ = [
    "Qwen3LayerConfig",
    "Qwen3LayerImporter",
    "Qwen3ModelImporter",
    "apply_qwen3_vllm_profile",
    "import_qwen3_layer",
    "import_qwen3_model",
    "register_importers",
]
