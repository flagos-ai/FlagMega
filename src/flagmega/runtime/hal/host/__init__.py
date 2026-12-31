# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host OS HAL selection (orthogonal to accelerator DeviceHal)."""

from __future__ import annotations

import sys
from functools import lru_cache

from flagmega.runtime.hal.host.base import BaseHostHal, HostHal
from flagmega.runtime.hal.host.linux import LinuxHostHal


@lru_cache(maxsize=1)
def current_host_hal() -> HostHal:
    if sys.platform.startswith("linux"):
        return LinuxHostHal()
    return BaseHostHal()


__all__ = ["BaseHostHal", "HostHal", "LinuxHostHal", "current_host_hal"]
