# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoints for ``flagmega lint``."""

from __future__ import annotations

from flagmega.lint.cli.command import HELP, add_options, run

__all__ = ["HELP", "add_options", "run"]
