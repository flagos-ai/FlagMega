# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility namespace for trusted artifacts emitted with older import paths."""

from pathlib import Path

# Old verified source files name this package. Its kernels now live with the
# compiler-owned implementations, which new artifacts import directly.
__path__.append(str(Path(__file__).resolve().parents[4] / "codegen/triton/kernels/_shared/jit"))
