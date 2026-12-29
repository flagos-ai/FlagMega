# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical operation categories and auto-discovered kernel family registry."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

OP_CATEGORIES: tuple[str, ...] = (
    "attention",
    "recurrent",
    "matmul",
    "quantized",
    "moe",
    "norm",
    "residual",
    "elementwise",
    "tensor",
    "embedding",
    "sampling",
    "distributed",
    "fused",
)
OP_CATEGORY_SET: frozenset[str] = frozenset(OP_CATEGORIES)

_DECLARED_KERNEL_FAMILIES: dict[str, str] = {}
_DECLARED_VERSION: int = 0
_DECLARED_FAMILY_LOADERS: list[Callable[[], None]] = []
_RAN_DECLARED_LOADERS: set[int] = set()
_LOADING_DECLARED_FAMILIES: bool = False


def register_declared_kernel_family(family: str, category: str) -> None:
    """Declare a kernel family's canonical category independently of template directory layout."""
    global _DECLARED_VERSION
    if category not in OP_CATEGORY_SET:
        raise ValueError(f"Unknown op category {category!r}; expected one of {OP_CATEGORIES}.")
    existing = _DECLARED_KERNEL_FAMILIES.get(family)
    if existing is not None and existing != category:
        raise ValueError(
            f"Kernel family {family!r} already declared under {existing!r}, cannot re-declare as {category!r}."
        )
    if existing is None:
        _DECLARED_KERNEL_FAMILIES[family] = category
        _DECLARED_VERSION += 1


def register_declared_families_loader(loader: Callable[[], None]) -> None:
    """Register a backend callback that populates explicit kernel family category declarations."""
    if loader not in _DECLARED_FAMILY_LOADERS:
        _DECLARED_FAMILY_LOADERS.append(loader)


def _ensure_declared_families_loaded() -> None:
    """Invoke any registered backend declaration loaders lazily (re-entrancy safe)."""
    global _LOADING_DECLARED_FAMILIES
    if _LOADING_DECLARED_FAMILIES:
        return
    _LOADING_DECLARED_FAMILIES = True
    try:
        for loader in tuple(_DECLARED_FAMILY_LOADERS):
            token = id(loader)
            if token not in _RAN_DECLARED_LOADERS:
                _RAN_DECLARED_LOADERS.add(token)
                loader()
    finally:
        _LOADING_DECLARED_FAMILIES = False


def _record_family_category(discovered: dict[str, str], family: str, category: str) -> None:
    existing = discovered.get(family)
    if existing is not None and existing != category:
        raise ValueError(
            f"Kernel family {family!r} appears under multiple categories: "
            f"{existing!r} and {category!r}"
        )
    discovered[family] = category


def _discover_op_catalog_families(ops_root: Path) -> dict[str, str]:
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    discovered: dict[str, str] = {}
    if not ops_root.is_dir():
        return discovered
    for category_dir in sorted(ops_root.iterdir()):
        if not category_dir.is_dir() or category_dir.name not in OP_CATEGORY_SET:
            continue
        catalog = category_dir / "codegen" / "catalog.toml"
        if not catalog.is_file():
            continue
        with catalog.open("rb") as source:
            doc = tomllib.load(source)
        for key in ("implementations", "ordinary_decode_implementations", "shared_templates", "template_recipes"):
            for entry in doc.get(key, ()):
                family = entry.get("family")
                if isinstance(family, str) and family:
                    _record_family_category(discovered, family, category_dir.name)
        for family in doc.get("declared_families", ()):
            if isinstance(family, str) and family:
                _record_family_category(discovered, family, category_dir.name)
    return discovered


def _discover_template_families(codegen_root: Path) -> dict[str, str]:
    discovered: dict[str, str] = {}
    template_roots = (
        codegen_root / "triton" / "kernels",
        codegen_root / "cpp" / "templates" / "kernels",
    )
    for root in template_roots:
        if not root.is_dir():
            continue
        for category_dir in sorted(root.iterdir()):
            if not category_dir.is_dir() or category_dir.name not in OP_CATEGORY_SET:
                continue
            for family_dir in sorted(category_dir.iterdir()):
                if not family_dir.is_dir() or family_dir.name == "__pycache__":
                    continue
                if any(f.is_file() and f.suffix != ".pyc" for f in family_dir.rglob("*")):
                    _record_family_category(discovered, family_dir.name, category_dir.name)
    ops_root = codegen_root.parent.parent / "ops"
    if ops_root.is_dir():
        for category_dir in sorted(ops_root.iterdir()):
            if not category_dir.is_dir() or category_dir.name not in OP_CATEGORY_SET:
                continue
            for root in (
                category_dir / "codegen" / "triton" / "templates",
                category_dir / "codegen" / "cpp" / "templates" / "kernels",
            ):
                if not root.is_dir():
                    continue
                for family_dir in sorted(root.iterdir()):
                    if not family_dir.is_dir() or family_dir.name.startswith((".", "_")):
                        continue
                    if any(f.is_file() and f.suffix != ".pyc" for f in family_dir.rglob("*")):
                        _record_family_category(discovered, family_dir.name, category_dir.name)
        for family, category in _discover_op_catalog_families(ops_root).items():
            _record_family_category(discovered, family, category)
    return discovered


class KernelFamilyRegistry(Mapping[str, str]):
    """Auto-discovering kernel family -> category mapping with explicit plugin registration."""

    def __init__(self, codegen_root: Path | None = None, *, include_builtin_declarations: bool = True) -> None:
        self._codegen_root = codegen_root or Path(__file__).resolve().parent
        self._include_builtin_declarations = include_builtin_declarations
        self._registered: dict[str, str] = {}
        self._entries: dict[str, str] | None = None
        self._loaded_declared_version: int = -1

    def declared_category(self, family: str) -> str | None:
        """Return the explicitly declared category without inspecting kernel template directories."""
        if family in self._registered:
            return self._registered[family]
        if self._include_builtin_declarations:
            _ensure_declared_families_loaded()
            if family in _DECLARED_KERNEL_FAMILIES:
                return _DECLARED_KERNEL_FAMILIES[family]
            return _discover_op_catalog_families(self._codegen_root.parent.parent / "ops").get(family)
        return None

    def _merge_with_conflict_check(self, target: dict[str, str], source: Mapping[str, str], label: str) -> None:
        for family, category in source.items():
            existing = target.get(family)
            if existing is not None and existing != category:
                raise ValueError(
                    f"Kernel family {family!r} registered under {existing!r} conflicts with "
                    f"{label} category {category!r}."
                )
            target[family] = category

    def _ensure_loaded(self) -> dict[str, str]:
        if self._entries is None:
            combined: dict[str, str] = {}
            if self._include_builtin_declarations:
                _ensure_declared_families_loaded()
                combined.update(_DECLARED_KERNEL_FAMILIES)
                self._loaded_declared_version = _DECLARED_VERSION
            self._merge_with_conflict_check(combined, self._registered, "explicit registration")
            discovered = _discover_template_families(self._codegen_root)
            self._merge_with_conflict_check(combined, discovered, "template directory")
            self._entries = combined
        elif self._include_builtin_declarations:
            _ensure_declared_families_loaded()
            if self._loaded_declared_version != _DECLARED_VERSION:
                self._merge_with_conflict_check(self._entries, _DECLARED_KERNEL_FAMILIES, "declared category")
                self._loaded_declared_version = _DECLARED_VERSION
        return self._entries

    def register(self, family: str, category: str) -> None:
        if category not in OP_CATEGORY_SET:
            raise ValueError(f"Unknown op category {category!r}; expected one of {OP_CATEGORIES}.")
        entries = self._ensure_loaded()
        existing = entries.get(family)
        if existing is not None and existing != category:
            raise ValueError(
                f"Kernel family {family!r} already registered under {existing!r}, cannot re-register as {category!r}."
            )
        self._registered[family] = category
        entries[family] = category

    def __getitem__(self, key: str) -> str:
        return self._ensure_loaded()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._ensure_loaded())

    def __len__(self) -> int:
        return len(self._ensure_loaded())


KERNEL_FAMILY_CATEGORIES: KernelFamilyRegistry = KernelFamilyRegistry()


def register_kernel_family(family: str, category: str) -> None:
    """Register a kernel family under a canonical operator category."""
    KERNEL_FAMILY_CATEGORIES.register(family, category)


__all__ = [
    "KERNEL_FAMILY_CATEGORIES",
    "OP_CATEGORIES",
    "OP_CATEGORY_SET",
    "KernelFamilyRegistry",
    "register_declared_families_loader",
    "register_declared_kernel_family",
    "register_kernel_family",
]
