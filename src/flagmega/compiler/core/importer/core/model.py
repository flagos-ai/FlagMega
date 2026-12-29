# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Architecture-dispatched model import entry point used by the CLI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from threading import RLock

from flagmega.compiler.core.importer.core.checkpoint import Checkpoint, checkpoint_from_path
from flagmega.compiler.core.importer.core.ragged import RaggedBatch
from flagmega.compiler.core.importer.core.registry import ModelImporterRegistry, set_importer_bootstrap_loader
from flagmega.errors import ImporterError
from flagmega.ir import IRModule, verify_module
from flagmega.ir.schemas.shape_bucket import DECLARATION_SCHEMA_V2, parse_shape_bucket

_IMPORTERS_LOCK = RLock()
_IMPORTERS_LOADED = False
_IMPORTERS_LOADING = False


def register_builtin_importers(registry: ModelImporterRegistry) -> None:
    """Discover and register all built-in model importers from ``compiler/models``."""
    from flagmega.compiler.models import register_builtin_models

    register_builtin_models(registry)


def ensure_builtin_importers_loaded() -> None:
    """Lazily discover and register built-in model importers on first lookup."""
    global _IMPORTERS_LOADED, _IMPORTERS_LOADING
    with _IMPORTERS_LOCK:
        if _IMPORTERS_LOADED or _IMPORTERS_LOADING:
            return
        _IMPORTERS_LOADING = True
        try:
            register_builtin_importers(importer_registry)
            _IMPORTERS_LOADED = True
        finally:
            _IMPORTERS_LOADING = False


importer_registry = ModelImporterRegistry(loader=ensure_builtin_importers_loaded)
set_importer_bootstrap_loader(ensure_builtin_importers_loaded)


def import_model_layer(
    checkpoint: Checkpoint | str,
    *,
    layer: int = 0,
    revision: str | None = None,
    numerical_profile: str = "nncase",
    max_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
    shape_bucket: Mapping[str, object] | None = None,
    buckets: Sequence[tuple[str, int, int]] | None = None,
    enable_shape_bucket: bool = True,
    entry: str | None = None,
    context_tokens: int | None = None,
    num_tokens: int = 1,
    qsa_query_block: int = 1,
    in_place_gguf: bool = False,
) -> IRModule:
    """Import one layer after resolving the architecture from the checkpoint."""
    return _import(
        checkpoint, layer, revision, numerical_profile, max_batched_tokens, max_num_seqs,
        shape_bucket, buckets, enable_shape_bucket, entry, True, in_place_gguf,
        context_tokens=context_tokens, num_tokens=num_tokens, qsa_query_block=qsa_query_block,
    )


def import_model(
    checkpoint: Checkpoint | str,
    *,
    revision: str | None = None,
    numerical_profile: str = "nncase",
    max_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
    shape_bucket: Mapping[str, object] | None = None,
    buckets: Sequence[tuple[str, int, int]] | None = None,
    enable_shape_bucket: bool = True,
    entry: str | None = None,
    context_tokens: int | None = None,
    num_tokens: int = 1,
    qsa_query_block: int = 1,
    cuda_graph_decode: bool = True,
    in_place_gguf: bool = False,
) -> IRModule:
    """Import a complete supported model after architecture dispatch."""
    return _import(
        checkpoint, None, revision, numerical_profile, max_batched_tokens, max_num_seqs,
        shape_bucket, buckets, enable_shape_bucket, entry, cuda_graph_decode, in_place_gguf,
        context_tokens=context_tokens, num_tokens=num_tokens, qsa_query_block=qsa_query_block,
    )


def _import(
    checkpoint, layer, revision, profile, token_limit, seq_limit, shape_bucket, buckets, enable, entry,
    cuda_graph_decode=True, in_place_gguf=False, *, context_tokens=None, num_tokens=1, qsa_query_block=1,
):
    source = (
        checkpoint_from_path(checkpoint, in_place_gguf=in_place_gguf)
        if isinstance(checkpoint, (str, Path))
        else checkpoint
    )
    spec = importer_registry.resolve(source.config, full_model=layer is None)
    transform = spec.numerical_transform(profile)
    if shape_bucket is not None and buckets is not None:
        raise ImporterError("Specify either shape_bucket or buckets.")
    if shape_bucket is not None:
        shape_bucket = parse_shape_bucket(shape_bucket)
        if shape_bucket["schema"] != DECLARATION_SCHEMA_V2:
            raise ImporterError("New imports require a ShapeBucket/v2 declaration.")
    variables = {} if shape_bucket is None else shape_bucket.get("variables", {})
    if token_limit is None:
        token_limit = (
            max(high for _, _, high in buckets) if buckets else
            variables.get("tokens", variables.get("prefix_tokens", {})).get("max")
        )
    if seq_limit is None:
        seq_limit = variables.get("num_seqs", {}).get("max")
    batch = RaggedBatch(
        RaggedBatch.max_batched_tokens if token_limit is None else token_limit,
        RaggedBatch.max_num_seqs if seq_limit is None else seq_limit,
    )
    if not spec.supports_explicit_context_options and (
        context_tokens is not None or num_tokens != 1 or qsa_query_block != 1
    ):
        raise ImporterError(f"Importer {spec.name!r} does not accept context_tokens, num_tokens, or qsa_query_block.")
    extra = (
        {"context_tokens": context_tokens, "num_tokens": num_tokens, "qsa_query_block": qsa_query_block}
        if spec.supports_explicit_context_options else {}
    )
    if layer is None:
        assert spec.import_model is not None
        options = (
            {"buckets": buckets, "cuda_graph_decode": cuda_graph_decode, **extra}
            if spec.supports_explicit_context_options else {}
        )
        module = spec.import_model(source, revision, batch=batch, **options)
    else:
        module = spec.import_layer(source, layer, revision, batch=batch, **extra)
    module = select_entry(module, entry)
    declaration = module.metadata.get("shape_bucket")
    if declaration is None and (token_limit is not None or seq_limit is not None or shape_bucket is not None):
        raise ImporterError(f"Importer {spec.name!r} does not expose a dynamic batch contract.")
    if buckets is not None and not spec.supports_explicit_context_options:
        axes = declaration["variables"]
        declaration = batch.declaration(
            logits="logits_rows" in axes, sequences="num_seqs" in axes,
            token_axis="prefix_tokens" if "prefix_tokens" in axes else "tokens", ranges=buckets,
        )
    if shape_bucket is not None:
        declaration = shape_bucket
    if declaration is not None:
        if not enable:
            declaration = {**declaration, "enable": False}
        module = replace(module, metadata={**module.metadata, "shape_bucket": declaration})
    return verify_module(transform(module))


def select_entry(module: IRModule, entry: str | None) -> IRModule:
    if entry is None or entry == module.entry:
        return module
    function = module.function_map.get(entry)
    if function is None or function.attrs.get("calling_convention") == "device":
        raise ImporterError(f"Unknown model entry {entry!r}.")
    if module.stage not in {"imported", "canonical"}:
        raise ImporterError("Selecting a new entry requires an imported or canonical checkpoint.")
    return replace(module, entry=entry)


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


__all__ = [
    "apply_numerical_profile",
    "import_model",
    "import_model_layer",
    "importer_registry",
    "register_builtin_importers",
]
