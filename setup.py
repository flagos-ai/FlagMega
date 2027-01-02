# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Package the standalone src/ftt C++ header library inside the flagmega wheel."""

from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

_REPO_ROOT = Path(__file__).resolve().parent
_FTT_ROOT = _REPO_ROOT / "src" / "ftt"


class build_py(_build_py):
    """Mirror the FTT include tree, including ISA bindings, into flagmega/_ftt in the wheel."""

    def run(self) -> None:
        super().run()
        if not _FTT_ROOT.is_dir():
            return
        target_root = Path(self.build_lib) / "flagmega" / "_ftt"
        include_src = _FTT_ROOT / "include"
        if include_src.is_dir():
            for header in sorted((*include_src.rglob("*.h"), *include_src.rglob("*.inc"))):
                rel = header.relative_to(_FTT_ROOT)
                dest = target_root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(header, dest)
        license_src = _FTT_ROOT / "THIRD-PARTY-LICENSE"
        if license_src.is_file():
            dest = target_root / "THIRD-PARTY-LICENSE"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(license_src, dest)


setup(cmdclass={"build_py": build_py})
