# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Vendor-extensible accelerator discovery and lease visibility registry."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping, Sequence
from typing import Any

from flagmega.optimize.core.discovery.ascend.probe import detect_ascend_devices
from flagmega.optimize.core.discovery.nvidia.probe import detect_nvidia_devices, parse_devices
from flagmega.optimize.core.errors import ResourceError

DeviceDiscoveryProvider = Callable[[Sequence[str] | None], list[dict[str, Any]]]
VisibilityEnvProvider = Callable[[Sequence[Any], MutableMapping[str, str]], None]


def _apply_nvidia_visibility(leases: Sequence[Any], environment: MutableMapping[str, str]) -> None:
    uuids = [str(lease.device.get("uuid") or "") for lease in leases]
    visible = ",".join(uuids) if all(uuids) else ",".join(str(lease.index) for lease in leases)
    environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    environment["CUDA_VISIBLE_DEVICES"] = visible


def _apply_ascend_visibility(leases: Sequence[Any], environment: MutableMapping[str, str]) -> None:
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    environment["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(lease.index) for lease in leases)


_PROVIDERS: dict[str, DeviceDiscoveryProvider] = {
    "nvidia": detect_nvidia_devices,
    "ascend": detect_ascend_devices,
}
_VISIBILITY_PROVIDERS: dict[str, VisibilityEnvProvider] = {
    "nvidia": _apply_nvidia_visibility,
    "ascend": _apply_ascend_visibility,
}


def register_discovery_provider(
    vendor: str,
    provider: DeviceDiscoveryProvider,
    *,
    visibility_env: VisibilityEnvProvider | None = None,
) -> None:
    """Register or replace a vendor accelerator discovery callback."""
    _PROVIDERS[vendor] = provider
    if visibility_env is not None:
        _VISIBILITY_PROVIDERS[vendor] = visibility_env


def apply_lease_visibility_env(leases: Sequence[Any], environment: MutableMapping[str, str]) -> None:
    """Apply vendor-specific device-visibility environment variables for ``leases``."""
    if not leases:
        return
    vendors = {str(lease.device.get("vendor") or "nvidia") for lease in leases}
    if len(vendors) > 1:
        raise ResourceError(f"A job cannot combine device leases from multiple vendors: {sorted(vendors)}.")
    (vendor,) = vendors
    handler = _VISIBILITY_PROVIDERS.get(vendor) or _apply_nvidia_visibility
    handler(leases, environment)


def detect_devices(
    argv: Sequence[str] | None = None,
    *,
    vendor: str | None = None,
) -> list[dict[str, Any]]:
    """Discover devices of the requested vendor, or probe registered vendors in order."""
    if vendor is not None:
        provider = _PROVIDERS.get(vendor)
        if provider is None:
            return []
        return provider(argv)
    if argv is not None:
        first = next(iter(_PROVIDERS.values()), None)
        return first(argv) if first is not None else []
    for provider in _PROVIDERS.values():
        devices = provider(None)
        if devices:
            return devices
    return []


__all__ = [
    "DeviceDiscoveryProvider",
    "VisibilityEnvProvider",
    "apply_lease_visibility_env",
    "detect_devices",
    "parse_devices",
    "register_discovery_provider",
]
