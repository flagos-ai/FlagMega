# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Vertical op-domain slices with automatic evaluator and distribution discovery."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from types import ModuleType

_OPS_ROOT = Path(__file__).resolve().parent
_TRITON_OP_CODEGEN_LOADED = False
_CPP_OP_CODEGEN_LOADED = False


def _discover_domain_submodules(submodule_name: str) -> tuple[ModuleType, ...]:
    modules: list[ModuleType] = []
    for entry in sorted(_OPS_ROOT.iterdir()):
        if not entry.is_dir() or entry.name.startswith((".", "_")):
            continue
        if (entry / f"{submodule_name}.py").is_file():
            modules.append(import_module(f"{__name__}.{entry.name}.{submodule_name}"))
    return tuple(modules)


def _iter_op_domains() -> tuple[Path, ...]:
    return tuple(
        entry for entry in sorted(_OPS_ROOT.iterdir(), key=lambda p: p.name)
        if entry.is_dir() and not entry.name.startswith((".", "_"))
    )


def iter_op_codegen_catalog_paths() -> tuple[Path, ...]:
    """Return all per-category ``compiler/ops/<domain>/codegen/catalog.toml`` paths."""
    return tuple(
        path
        for domain in _iter_op_domains()
        if (path := domain / "codegen" / "catalog.toml").is_file()
    )


def iter_op_platform_catalog_paths(vendor: str, arch: str, *, ops_root: Path | None = None) -> tuple[Path, ...]:
    """Return all ``compiler/ops/<domain>/codegen/platforms/<vendor>/<arch>.toml`` paths."""
    root = _OPS_ROOT if ops_root is None else ops_root
    if not root.is_dir():
        return ()
    return tuple(
        path
        for domain in sorted(root.iterdir(), key=lambda p: p.name)
        if domain.is_dir() and not domain.name.startswith((".", "_"))
        and (path := domain / "codegen" / "platforms" / vendor / f"{arch}.toml").is_file()
    )


def iter_op_triton_template_roots() -> tuple[tuple[str, Path], ...]:
    """Return ``(category, root)`` pairs for every op category's Triton template directory."""
    return tuple(
        (domain.name, root)
        for domain in _iter_op_domains()
        if (root := domain / "codegen" / "triton" / "templates").is_dir()
    )


def iter_op_cpp_template_roots() -> tuple[tuple[str, Path], ...]:
    """Return ``(category, root)`` pairs for every op category's C++ template directory."""
    return tuple(
        (domain.name, root)
        for domain in _iter_op_domains()
        if (root := domain / "codegen" / "cpp" / "templates").is_dir()
    )


def iter_op_cpp_include_dirs() -> tuple[Path, ...]:
    """Return every op category's C++ header-only ``include/`` root directory."""
    return tuple(
        root
        for domain in _iter_op_domains()
        if (root := domain / "codegen" / "cpp" / "include").is_dir()
    )


def _import_package_tree(root: Path, package_prefix: str, *, skip_dirs: frozenset[str]) -> tuple[ModuleType, ...]:
    modules: list[ModuleType] = []
    if not root.is_dir():
        return ()
    if (root / "__init__.py").is_file():
        modules.append(import_module(package_prefix))
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if any(part.startswith((".", "_")) or part in skip_dirs for part in rel.parts[:-1]):
            continue
        if path.name.startswith("_"):
            continue
        dotted = ".".join(rel.with_suffix("").parts)
        modules.append(import_module(f"{package_prefix}.{dotted}"))
    return tuple(modules)


def ensure_triton_op_codegen_loaded() -> tuple[ModuleType, ...]:
    """Discover and import every ``compiler/ops/<domain>/codegen/triton/`` module."""
    global _TRITON_OP_CODEGEN_LOADED
    if _TRITON_OP_CODEGEN_LOADED:
        return ()
    _TRITON_OP_CODEGEN_LOADED = True
    loaded: list[ModuleType] = []
    for domain in _iter_op_domains():
        triton_dir = domain / "codegen" / "triton"
        loaded.extend(
            _import_package_tree(
                triton_dir,
                f"{__name__}.{domain.name}.codegen.triton",
                skip_dirs=frozenset({"include", "kernels", "platforms", "templates", "tests"}),
            )
        )
    return tuple(loaded)


def ensure_cpp_op_codegen_loaded() -> tuple[ModuleType, ...]:
    """Discover and import every ``compiler/ops/<domain>/codegen/cpp/`` module."""
    global _CPP_OP_CODEGEN_LOADED
    if _CPP_OP_CODEGEN_LOADED:
        return ()
    _CPP_OP_CODEGEN_LOADED = True
    loaded: list[ModuleType] = []
    for domain in _iter_op_domains():
        cpp_dir = domain / "codegen" / "cpp"
        loaded.extend(
            _import_package_tree(
                cpp_dir,
                f"{__name__}.{domain.name}.codegen.cpp",
                skip_dirs=frozenset({"include", "kernels", "platforms", "templates", "tests"}),
            )
        )
    return tuple(loaded)


def iter_evaluator_modules() -> tuple[ModuleType, ...]:
    """Discover and import every ``compiler/ops/<domain>/evaluate.py`` module."""
    return _discover_domain_submodules("evaluate")


def ensure_distributed_providers_loaded() -> tuple[ModuleType, ...]:
    """Discover and import every ``compiler/ops/<domain>/distribute.py`` module."""
    return _discover_domain_submodules("distribute")


def ensure_fusion_matchers_loaded() -> tuple[ModuleType, ...]:
    """Discover and import high-level fusion matcher modules in the fused op domain."""
    fused_dir = _OPS_ROOT / "fused"
    modules: list[ModuleType] = []
    for path in sorted(fused_dir.rglob("fuse_*.py")):
        relative = path.relative_to(fused_dir)
        if path.stem == "fuse_regions" or any(part in {"codegen", "tests"} for part in relative.parts[:-1]):
            continue
        dotted = ".".join(relative.with_suffix("").parts)
        modules.append(import_module(f"{__name__}.fused.{dotted}"))
    return tuple(modules)


__all__ = [
    "ensure_cpp_op_codegen_loaded",
    "ensure_distributed_providers_loaded",
    "ensure_fusion_matchers_loaded",
    "ensure_triton_op_codegen_loaded",
    "iter_evaluator_modules",
    "iter_op_codegen_catalog_paths",
    "iter_op_cpp_include_dirs",
    "iter_op_cpp_template_roots",
    "iter_op_platform_catalog_paths",
    "iter_op_triton_template_roots",
]
