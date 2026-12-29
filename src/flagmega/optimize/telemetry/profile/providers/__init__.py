# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device-type registry for profiler providers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from flagmega.optimize.telemetry.profile.providers.ascend.profiler import AscendProfilerProvider
from flagmega.optimize.telemetry.profile.providers.nvidia.profiler import CudaProfilerProvider


class ProfilerProvider(Protocol):
    extension_hint: str

    def build_profiler(self, torch: Any, device: Any, fallback: Callable[[], Any]) -> Any: ...
    def device_info(self, torch: Any, namespace: Any, properties: Any) -> dict[str, str]: ...


_DEFAULT_PROVIDER: ProfilerProvider = CudaProfilerProvider()
_PROVIDERS: dict[str, ProfilerProvider] = {
    "cuda": _DEFAULT_PROVIDER,
    "npu": AscendProfilerProvider(),
}


def extension_hint_for(device_type: str) -> str:
    """Return the accelerator Python extension name hint for ``device_type``."""
    provider = _PROVIDERS.get(device_type)
    if provider is not None:
        return getattr(provider, "extension_hint", "the accelerator extension")
    if device_type and device_type not in {"cpu", "cuda"}:
        return f"torch_{device_type}"
    return "the accelerator extension"


def register_profiler_provider(device_type: str, provider: ProfilerProvider) -> None:
    """Register or replace a profiler provider for ``device_type``."""
    _PROVIDERS[device_type] = provider


def profiler_provider_for(device_type: str) -> ProfilerProvider:
    """Return the registered provider for ``device_type``, falling back to the default."""
    return _PROVIDERS.get(device_type, _DEFAULT_PROVIDER)


__all__ = [
    "ProfilerProvider",
    "extension_hint_for",
    "profiler_provider_for",
    "register_profiler_provider",
]
