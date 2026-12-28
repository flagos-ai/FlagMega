# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Vendor-extensible accelerator discovery registry."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from flagmega.optimize.core.discovery.ascend.probe import detect_ascend_devices
from flagmega.optimize.core.discovery.nvidia.probe import detect_nvidia_devices, parse_devices

DeviceDiscoveryProvider = Callable[[Sequence[str] | None], list[dict[str, Any]]]

_PROVIDERS: dict[str, DeviceDiscoveryProvider] = {
    "nvidia": detect_nvidia_devices,
    "ascend": detect_ascend_devices,
}
_DEFAULT_ORDER: tuple[str, ...] = ("nvidia", "ascend")


def register_discovery_provider(vendor: str, provider: DeviceDiscoveryProvider) -> None:
    """Register or replace a vendor accelerator discovery callback."""
    _PROVIDERS[vendor] = provider


def detect_devices(
    argv: Sequence[str] | None = None,
    *,
    vendor: str | None = None,
) -> list[dict[str, Any]]:
    """Discover devices of the requested vendor, or probe built-in vendors in order."""
    if vendor is not None:
        provider = _PROVIDERS.get(vendor)
        if provider is None:
            return detect_nvidia_devices(argv)
        return provider(argv)
    if argv is not None:
        return detect_nvidia_devices(argv)
    for name in _DEFAULT_ORDER:
        provider = _PROVIDERS.get(name)
        if provider is not None:
            devices = provider(None)
            if devices:
                return devices
    return []


__all__ = [
    "DeviceDiscoveryProvider",
    "detect_devices",
    "parse_devices",
    "register_discovery_provider",
]
