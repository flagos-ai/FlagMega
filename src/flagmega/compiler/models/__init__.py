# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model-specific importer slices with automatic plugin discovery.

Adding a new model family requires only creating ``compiler/models/<model>/``
with a ``register_importers(registry)`` hook in its ``__init__.py``; core
importer dispatch discovers it automatically without modifying shared tables.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flagmega.compiler.core.importer.core.registry import ModelImporterRegistry

_MODELS_ROOT = Path(__file__).resolve().parent


def _discover_model_modules() -> tuple[str, ...]:
    names: list[str] = []
    if (_MODELS_ROOT / "ggml_decoder.py").is_file():
        names.append("ggml_decoder")
    for entry in sorted(_MODELS_ROOT.iterdir(), key=lambda p: p.name):
        if entry.is_dir() and not entry.name.startswith("_") and (entry / "__init__.py").is_file():
            names.append(entry.name)
    return tuple(names)


def register_builtin_models(registry: ModelImporterRegistry) -> None:
    """Import every model slice and invoke its ``register_importers(registry)`` hook."""
    for name in _discover_model_modules():
        module = import_module(f"{__name__}.{name}")
        register = getattr(module, "register_importers", None)
        if callable(register):
            register(registry)


__all__ = ["register_builtin_models"]
