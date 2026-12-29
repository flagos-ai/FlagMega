# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-MoE / Qwen4-Exp model importer slice."""

from flagmega.compiler.core.importer.core.checkpoint import Checkpoint
from flagmega.compiler.core.importer.core.registry import ModelImporterRegistry, ModelImporterSpec
from flagmega.compiler.models.qwen4_moe.config import Qwen4MoeConfig
from flagmega.compiler.models.qwen4_moe.importer import Qwen4MoeImporter
from flagmega.ir import IRModule


def _import_qwen4_exp_layer(source: Checkpoint, layer: int, revision: str | None) -> IRModule:
    from flagmega.compiler.models.qwen4.partition import Qwen4ExpImporter

    return Qwen4ExpImporter(source, layers=(layer,), revision=revision or "qwen4exp-gguf").import_module()


def _import_qwen4_exp_model(source: Checkpoint, revision: str | None) -> IRModule:
    from flagmega.compiler.models.qwen4.partition import Qwen4ExpImporter

    return Qwen4ExpImporter(source, revision=revision or "qwen4exp-gguf").import_module()


def register_importers(registry: ModelImporterRegistry) -> None:
    from flagmega.compiler.core.importer.core.registry import register_gguf_architecture_adapter
    from flagmega.compiler.models.ggml_decoder import is_in_place_gguf
    from flagmega.compiler.models.qwen4_moe.gguf import config_from_gguf, tensor_aliases

    register_gguf_architecture_adapter(
        "qwen4exp",
        config_builder=config_from_gguf,
        alias_builder=tensor_aliases,
    )
    registry.register(ModelImporterSpec(
        "qwen4_moe",
        frozenset({
            "Qwen4MoeForConditionalGeneration",
            "Qwen4MoeForCausalLM",
            "Qwen4ExpForConditionalGeneration",
            "Qwen4ExpForCausalLM",
        }),
        frozenset({"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4exp"}),
        lambda source, layer, revision, **options: (
            _import_qwen4_exp_layer(source, layer, revision)
            if is_in_place_gguf(source)
            else Qwen4MoeImporter(
                source, layer=layer, revision=revision,
                context_tokens=options.get("context_tokens"),
                num_tokens=options.get("num_tokens", 1),
                qsa_query_block=options.get("qsa_query_block", 1),
            ).import_module()
        ),
        lambda source, revision, **options: (
            _import_qwen4_exp_model(source, revision)
            if is_in_place_gguf(source)
            else Qwen4MoeImporter(
                source, revision=revision, buckets=options.get("buckets"),
                context_tokens=options.get("context_tokens"),
                num_tokens=options.get("num_tokens", 1),
                qsa_query_block=options.get("qsa_query_block", 1),
                cuda_graph_decode=options.get("cuda_graph_decode", True),
            ).import_module()
        ),
        supports_explicit_context_options=True,
    ))


__all__ = ["Qwen4MoeConfig", "Qwen4MoeImporter", "register_importers"]
