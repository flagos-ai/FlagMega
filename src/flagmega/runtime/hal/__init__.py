# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Orthogonal HostHal (OS) and DeviceHal (accelerator) abstractions."""

from flagmega.runtime.hal.amd.hal import AmdDeviceHal
from flagmega.runtime.hal.ascend.hal import AscendDeviceHal
from flagmega.runtime.hal.base import BaseDeviceHal, DeviceHal
from flagmega.runtime.hal.base import DeviceProperties as DeviceProperties
from flagmega.runtime.hal.cpu.hal import CpuDeviceHal
from flagmega.runtime.hal.enflame.hal import EnflameDeviceHal
from flagmega.runtime.hal.hexagon.hal import HexagonDeviceHal
from flagmega.runtime.hal.host import BaseHostHal, HostHal, LinuxHostHal, current_host_hal
from flagmega.runtime.hal.iluvatar.hal import IluvatarDeviceHal
from flagmega.runtime.hal.nvidia.hal import NvidiaDeviceHal
from flagmega.runtime.hal.spacemit.hal import SpacemitDeviceHal


def builtin_device_hals() -> tuple[DeviceHal, ...]:
    return (
        NvidiaDeviceHal(), AmdDeviceHal(), AscendDeviceHal(),
        IluvatarDeviceHal(), CpuDeviceHal(), SpacemitDeviceHal(), EnflameDeviceHal(), HexagonDeviceHal(),
    )


_BUILTIN_HALS = builtin_device_hals()


def builtin_device_hal(target: str) -> DeviceHal:
    return next((hal for hal in _BUILTIN_HALS if hal.supports_target(target)), BaseDeviceHal())


def active_device_hal(device=None, *, target: str | None = None) -> DeviceHal:
    """Resolve the active DeviceHal from an explicit target or runtime device."""
    if target is not None:
        return builtin_device_hal(target)
    if device is not None and str(device).startswith("cpu"):
        return next(hal for hal in _BUILTIN_HALS if hal.platform == "cpu")
    try:
        import torch

        if getattr(torch.version, "hip", None):
            return next(hal for hal in _BUILTIN_HALS if hal.platform == "amd")
        if device is None or str(device).startswith("cuda"):
            return next(hal for hal in _BUILTIN_HALS if hal.platform == "nvidia")
    except ImportError:
        pass
    return BaseDeviceHal()


__all__ = [
    "AmdDeviceHal",
    "AscendDeviceHal",
    "BaseDeviceHal",
    "BaseHostHal",
    "CpuDeviceHal",
    "DeviceHal",
    "DeviceProperties",
    "EnflameDeviceHal",
    "HexagonDeviceHal",
    "HostHal",
    "IluvatarDeviceHal",
    "LinuxHostHal",
    "NvidiaDeviceHal",
    "SpacemitDeviceHal",
    "active_device_hal",
    "builtin_device_hal",
    "builtin_device_hals",
    "current_host_hal",
]
