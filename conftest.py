# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Repository-wide pytest setup and suite selection rules.

1. Expose colocated checkout test subpackages when pytest runs against an
   installed wheel (which intentionally excludes ``*.tests`` packages).
2. Skip backend-, reflink-, or FlagCX-gated tests across both ``tests/`` and
   colocated ``src/flagmega/**/tests/`` when the environment does not satisfy
   their markers.
"""

from __future__ import annotations

import tempfile
from importlib import import_module
from pathlib import Path

import pytest

_CHECKOUT_PKG = (Path(__file__).resolve().parent / "src" / "flagmega").resolve()
_BACKENDS = ("nvidia", "amd", "ascend")
_FICLONE = 0x40049409

_reflink: bool | None = None


def _attach_checkout_test_paths() -> None:
    import flagmega

    installed_pkg = Path(flagmega.__file__).resolve().parent
    if installed_pkg == _CHECKOUT_PKG or not _CHECKOUT_PKG.is_dir():
        return
    parents: set[Path] = set()
    for test_dir in _CHECKOUT_PKG.rglob("tests"):
        if test_dir.is_dir() and (test_dir / "__init__.py").is_file():
            parents.add(test_dir.parent)
    for parent in sorted(parents, key=lambda p: len(p.parts)):
        rel = parent.relative_to(_CHECKOUT_PKG)
        module_name = "flagmega" if not rel.parts else "flagmega." + ".".join(rel.parts)
        try:
            module = import_module(module_name)
        except ImportError:
            continue
        module_path = getattr(module, "__path__", None)
        parent_str = str(parent)
        if module_path is not None and parent_str not in module_path:
            module_path.append(parent_str)


def active_backend() -> str:
    """The backend of the installed FlagTree wheel, or '' when unknown."""
    try:
        from triton import _flagtree_backend

        if _flagtree_backend.FLAGTREE_BACKEND:
            return _flagtree_backend.FLAGTREE_BACKEND
    except Exception:  # noqa: BLE001 - a missing wheel is not a collection error
        pass
    try:
        import torch
    except ImportError:
        return ""
    return "amd" if torch.version.hip else "nvidia"


def reflink_supported() -> bool:
    """True when the pytest temp filesystem supports file reflinks."""
    global _reflink
    if _reflink is None:
        try:
            import fcntl
        except ImportError:
            _reflink = False
            return False
        import os

        with tempfile.TemporaryDirectory(prefix="flagmega-reflink-") as directory:
            source = os.path.join(directory, "source")
            target = os.path.join(directory, "target")
            with open(source, "wb") as handle:
                handle.write(b"reflink-probe")
            with open(target, "wb"):
                pass
            try:
                with open(source, "rb") as src, open(target, "r+b") as dst:
                    fcntl.ioctl(dst.fileno(), _FICLONE, src.fileno())
            except OSError:
                _reflink = False
            else:
                _reflink = True
    return _reflink


def flagcx_available() -> bool:
    """True when the FlagTree wheel can resolve FlagCX device calls."""
    try:
        from triton.backends.nvidia.distributed import Distributed
    except Exception:  # noqa: BLE001 - a non-NVIDIA wheel has no distributed module
        return False
    try:
        return bool(Distributed().is_available)
    except Exception:  # noqa: BLE001
        return False


def pytest_collection_modifyitems(config, items):
    backend = active_backend()
    for item in items:
        for other in _BACKENDS:
            if other != backend and item.get_closest_marker(other):
                item.add_marker(pytest.mark.skip(reason=f"requires the {other} FlagTree backend"))
                break
        else:
            if item.get_closest_marker("requires_reflink") and not reflink_supported():
                item.add_marker(pytest.mark.skip(reason="filesystem does not support reflinks"))
            elif item.get_closest_marker("requires_flagcx") and not flagcx_available():
                item.add_marker(pytest.mark.skip(reason="FlagCX distributed runtime is not installed"))


_attach_checkout_test_paths()
