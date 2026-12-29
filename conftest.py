# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Expose colocated checkout test subpackages when pytest runs against an installed wheel.

The built FlagMega wheel intentionally excludes ``*.tests`` packages (see
``pyproject.toml``). When CI installs FlagMega from a wheel into
``site-packages`` and runs pytest from a checkout, production modules load
from the installed wheel (verifying packaged assets), while appending the
checkout's matching ``src/flagmega/<subpkg>`` directory to the tail of each
parent package's ``__path__`` allows colocated ``<module>/tests/`` packages to
be imported without installing any ``sys.meta_path`` hook or shadowing the
installed wheel's production modules.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

_CHECKOUT_PKG = (Path(__file__).resolve().parent / "src" / "flagmega").resolve()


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


_attach_checkout_test_paths()
