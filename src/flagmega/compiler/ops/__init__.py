# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Vertical op-domain slices with automatic evaluator and distribution discovery."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from types import ModuleType

_OPS_ROOT = Path(__file__).resolve().parent


def _discover_domain_submodules(submodule_name: str) -> tuple[ModuleType, ...]:
    modules: list[ModuleType] = []
    for entry in sorted(_OPS_ROOT.iterdir()):
        if not entry.is_dir() or entry.name.startswith((".", "_")):
            continue
        if (entry / f"{submodule_name}.py").is_file():
            modules.append(import_module(f"{__name__}.{entry.name}.{submodule_name}"))
    return tuple(modules)


def iter_evaluator_modules() -> tuple[ModuleType, ...]:
    """Discover and import every ``compiler/ops/<domain>/evaluate.py`` module."""
    return _discover_domain_submodules("evaluate")


def ensure_distributed_providers_loaded() -> tuple[ModuleType, ...]:
    """Discover and import every ``compiler/ops/<domain>/distribute.py`` module."""
    return _discover_domain_submodules("distribute")


def ensure_fusion_matchers_loaded() -> tuple[ModuleType, ...]:
    """Discover and import every high-level fusion matcher module under ``compiler/ops/fused/``."""
    fused_dir = _OPS_ROOT / "fused"
    if not fused_dir.is_dir():
        return ()
    modules: list[ModuleType] = []
    for path in sorted(fused_dir.glob("fuse_*.py")):
        if path.stem == "fuse_regions":
            continue
        modules.append(import_module(f"{__name__}.fused.{path.stem}"))
    return tuple(modules)


__all__ = [
    "ensure_distributed_providers_loaded",
    "ensure_fusion_matchers_loaded",
    "iter_evaluator_modules",
]
