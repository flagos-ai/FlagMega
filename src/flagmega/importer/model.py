# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Architecture-dispatched model import entry point used by the CLI."""

from __future__ import annotations

from pathlib import Path

from flagmega.importer.checkpoint import Checkpoint, checkpoint_from_path
from flagmega.errors import ImporterError
from flagmega.importer.glm5_moe import Glm5MoeImporter, Glm5MoeModelImporter
from flagmega.importer.llama3 import Llama3LayerImporter, Llama3ModelImporter
from flagmega.importer.numerics import VLLM_AE10_INDUCTOR_LEVEL3, VLLM_INDUCTOR_LEVEL3
from flagmega.importer.numerics.qwen3 import apply_qwen3_vllm_profile
from flagmega.importer.numerics.llama3 import apply_llama3_vllm_profile
from flagmega.importer.numerics.qwen3_5_moe import apply_qwen35_moe_vllm_profile
from flagmega.importer.qwen3 import Qwen3LayerImporter, Qwen3ModelImporter
from flagmega.importer.qwen3_5 import Qwen35Layer0Importer
from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
from flagmega.importer.qwen3_5_moe import Qwen35MoeImporter
from flagmega.importer.qwen4_moe import Qwen4MoeImporter
from flagmega.importer.qwen4 import Qwen4ModelImporter
from flagmega.importer.registry import ModelImporterRegistry, ModelImporterSpec
from flagmega.ir import IRModule, verify_module

importer_registry = ModelImporterRegistry()


def _register_builtin_importers() -> None:
    importer_registry.register(ModelImporterSpec(
        "llama3", frozenset({"LlamaForCausalLM"}), frozenset({"llama"}),
        lambda source, layer, revision, **options: Llama3LayerImporter(
            source, layer=layer, revision=revision, **options).import_module(),
        lambda source, revision, **options: Llama3ModelImporter(
            source, revision=revision, **options).import_module(),
        execution_modes=frozenset({"decode-1", "prefill"}),
        numerical_profiles={VLLM_INDUCTOR_LEVEL3: apply_llama3_vllm_profile},
    ))
    from flagmega.importer.dflash import DFlashImporter
    importer_registry.register(ModelImporterSpec(
        "dflash", frozenset({"DFlashForCausalLM"}), frozenset({"dflash"}),
        lambda source, layer, revision: DFlashImporter(source).import_module(),
        lambda source, revision: DFlashImporter(source).import_module(),
    ))
    importer_registry.register(ModelImporterSpec(
        "qwen3",
        frozenset({"Qwen3ForCausalLM"}),
        frozenset({"qwen3"}),
        lambda source, layer, revision, **options: Qwen3LayerImporter(
            source, layer=layer, revision=revision, **options
        ).import_module(),
        lambda source, revision, **options: Qwen3ModelImporter(
            source, revision=revision, **options
        ).import_module(),
        execution_modes=frozenset({"decode-1", "prefill"}),
        numerical_profiles={VLLM_INDUCTOR_LEVEL3: apply_qwen3_vllm_profile},
    ))
    importer_registry.register(
        ModelImporterSpec(
            "qwen3.5",
            frozenset({"Qwen3_5ForConditionalGeneration"}),
            frozenset({"qwen3_5"}),
            _import_qwen35_layer,
            lambda source, revision: Qwen35DenseImporter(source, revision=revision).import_module(),
        ))
    importer_registry.register(ModelImporterSpec(
        "glm5_moe",
        frozenset({"Glm5NextForConditionalGeneration"}),
        frozenset({"glm5_next_text"}),
        lambda source, layer, revision, **options: Glm5MoeImporter(source, layer=layer, revision=revision,
                                                                   **options).import_module(),
        lambda source, revision, **options: Glm5MoeModelImporter(source, revision=revision,
                                                                  **options).import_module(),
        execution_modes=frozenset({"decode-1"}),
    ))
    importer_registry.register(
        ModelImporterSpec(
            "qwen3.5_moe",
            frozenset({"Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoeForCausalLM"}),
            frozenset({"qwen3_5_moe", "qwen3_5_moe_text"}),
            lambda source, layer, revision, **options: Qwen35MoeImporter(source, layer=layer, revision=revision, **
                                                                         options).import_module(),
            lambda source, revision, **options: Qwen35MoeImporter(source, revision=revision, **options).import_module(),
            execution_modes=frozenset({"decode-1", "prefill"}),
            numerical_profiles={VLLM_AE10_INDUCTOR_LEVEL3: apply_qwen35_moe_vllm_profile},
        ))
    importer_registry.register(ModelImporterSpec(
        'qwen4exp', frozenset({'Qwen4ForCausalLM'}), frozenset({'qwen4_native_gguf'}),
        _qwen4_full_only, lambda source, revision, **options: Qwen4ModelImporter(source, revision=revision, **options).import_module(),
    ))

    importer_registry.register(ModelImporterSpec(
        "qwen4_moe",
        frozenset({"Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM",
                   "Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"}),
        frozenset({"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4exp"}),
        lambda source, layer, revision: Qwen4MoeImporter(source, layer=layer, revision=revision).import_module(),
        lambda source, revision: Qwen4MoeImporter(source, revision=revision).import_module(),
    ))


def _import_qwen35_layer(source: Checkpoint, layer: int, revision: str | None) -> IRModule:
    if layer != 0:
        from flagmega.errors import ImporterError

        raise ImporterError("Qwen3.5/Qwen3.8 single-layer import currently supports only layer 0.")
    return Qwen35Layer0Importer(source, revision=revision).import_module()


def _qwen4_full_only(*_args, **_kwargs):
    raise ImporterError('The Qwen4 compiler entry requires --full-model; partial layers are not a serving model.')


_register_builtin_importers()


def import_model_layer(
    checkpoint: Checkpoint | str,
    *,
    layer: int = 0,
    revision: str | None = None,
    numerical_profile: str = "nncase",
    mode: str = "decode-1",
    num_tokens: int = 1,
) -> IRModule:
    """Import one layer after resolving the architecture from ``config.json``."""

    source = checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
    spec = importer_registry.resolve(source.config, full_model=False)
    transform = spec.numerical_transform(numerical_profile)
    return transform(spec.import_layer(source, layer, revision, **_execution_options(spec, mode, num_tokens)))


def import_model(
    checkpoint: Checkpoint | str,
    *,
    revision: str | None = None,
    numerical_profile: str = "nncase",
    mode: str = "decode-1",
    num_tokens: int = 1,
    context_capacity: int | None = None,
    mtp_steps: int = 0,
    mtp_phase: str | None = None,
    fuse_hc_norm_prepare: bool = False,
    qwen4_grouped_moe: bool = False,
    qwen4_fuse_hc_b1: bool = False,
    qwen4_fuse_hc_b2: bool = False,
) -> IRModule:
    """Import a complete supported model after architecture dispatch."""

    if mtp_phase is not None and isinstance(checkpoint, (str, Path)):
        from flagmega.importer.qwen4_checkpoint import Qwen4GGUFCheckpoint
        source = Qwen4GGUFCheckpoint(checkpoint, include_mtp=True)
    else:
        source = checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
    spec = importer_registry.resolve(source.config, full_model=True)
    assert spec.import_model is not None
    transform = spec.numerical_transform(numerical_profile)
    options = _execution_options(spec, mode, num_tokens)
    if context_capacity is not None:
        if spec.name != 'qwen4exp':
            raise ImporterError(f'Explicit context_capacity is unsupported for {spec.name!r}.')
        options['context'] = context_capacity
    if mtp_phase is not None or mtp_steps != 0:
        if spec.name != 'qwen4exp' or mode != 'decode-1':
            raise ImporterError('MTP phases currently require the Qwen4 decode-1 importer.')
        options.update(mtp_phase=mtp_phase, mtp_steps=mtp_steps)
    if fuse_hc_norm_prepare:
        if spec.name != 'qwen4exp' or mtp_phase is None:
            raise ImporterError('HC norm preparation fusion requires Qwen4 MTP.')
        options['fuse_hc_norm_prepare'] = fuse_hc_norm_prepare
    if qwen4_grouped_moe or qwen4_fuse_hc_b1 or qwen4_fuse_hc_b2:
        if spec.name != 'qwen4exp' or mtp_phase not in ('target', 'round'):
            raise ImporterError('Grouped MoE / HC B1 requires the Qwen4 target or round importer.')
        options.update(qwen4_grouped_moe=qwen4_grouped_moe, qwen4_fuse_hc_b1=qwen4_fuse_hc_b1, qwen4_fuse_hc_b2=qwen4_fuse_hc_b2)
    return transform(spec.import_model(source, revision, **options))


def _execution_options(spec, mode, num_tokens):
    if mode not in spec.execution_modes:
        raise ImporterError(f"Importer {spec.name!r} does not support execution mode {mode!r}.")
    if type(num_tokens) is not int or num_tokens <= 0 or mode == "decode-1" and num_tokens != 1:
        raise ImporterError("num_tokens must be a positive integer; decode-1 requires exactly one token.")
    return {} if mode == "decode-1" else {"execution_phase": "prefill", "num_tokens": num_tokens}


def apply_numerical_profile(module: IRModule, profile: str) -> IRModule:
    """Apply a source-runtime contract to trusted imported Python IR.

    Reapplying the same contract is idempotent. Never silently reinterpret a
    checkpoint from another profile or mutate a lowered/distributed ABI.
    """
    if module.stage != "imported":
        raise ImporterError("Numerical profiles require imported IR; later checkpoints already encode their contract.")
    existing = module.metadata.get("numerical_contract", "nncase")
    if existing not in {"default", "nncase"} and existing != profile:
        raise ImporterError(f"Cannot change numerical contract {existing!r} to {profile!r}; re-import the model.")
    spec = importer_registry.resolve(module.metadata, full_model=False)
    transform = spec.numerical_transform(profile)
    return verify_module(transform(module))


__all__ = ["apply_numerical_profile", "import_model", "import_model_layer", "importer_registry"]
