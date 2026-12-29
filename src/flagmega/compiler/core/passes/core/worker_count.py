# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Defaults for parallel host-side compiler searches."""

import os


def default_search_workers() -> int:
    try:
        logical_workers = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        try:
            logical_workers = os.sysconf("SC_NPROCESSORS_ONLN")
        except (AttributeError, OSError, ValueError):
            logical_workers = 1
    return max(logical_workers // 2, 1)
