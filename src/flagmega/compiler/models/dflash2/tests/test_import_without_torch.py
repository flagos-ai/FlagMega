# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression test ensuring DFlash2 model registration does not eagerly import torch."""

from __future__ import annotations

import subprocess
import sys


def test_dflash2_model_package_imports_without_torch() -> None:
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "import flagmega.compiler.models.dflash2 as dflash2\n"
        "assert hasattr(dflash2, 'register_importers')\n"
        "assert hasattr(dflash2, 'quantize_group32_int8')\n"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
