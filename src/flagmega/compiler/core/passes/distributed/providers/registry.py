# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Auto-discovered distributed candidate provider plugin registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_REGISTERED_PROVIDERS: list[Callable[[], Any]] = []


def register_distributed_provider(factory: Callable[[], Any]) -> Callable[[], Any]:
    """Register a custom distributed candidate provider class or factory."""
    if factory not in _REGISTERED_PROVIDERS:
        _REGISTERED_PROVIDERS.append(factory)
    return factory


def registered_distributed_providers() -> tuple[Callable[[], Any], ...]:
    return tuple(_REGISTERED_PROVIDERS)


__all__ = [
    "register_distributed_provider",
    "registered_distributed_providers",
]
