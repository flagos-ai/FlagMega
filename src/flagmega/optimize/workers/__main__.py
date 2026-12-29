# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Detached worker CLI entry point (``python -m flagmega.optimize.workers exec-job``)."""

from __future__ import annotations

from flagmega.optimize.workers.lifecycle import main

if __name__ == "__main__":
    raise SystemExit(main())
