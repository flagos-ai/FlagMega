# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target protocol and explicit registry."""

from __future__ import annotations

from flagmega.contracts.target import Target as Target
from flagmega.targets.core.hardware_model import HardwareModel, load_hardware_model


class HardwareModelTarget:
    """Shared hardware profile lookup for machine-backed legacy targets."""

    @property
    def hardware_model(self) -> HardwareModel:
        try:
            return load_hardware_model(self.name)
        except FileNotFoundError:
            return load_hardware_model(f"{self.codegen_platform}/{self.codegen_architecture}")

_TARGETS: dict[str, Target] = {}


# Alternative graph backends of a registered target name, built on first use:
# (name, backend) -> factory or constructed target.
def register_target(target: Target) -> None:
    if target.name in _TARGETS:
        raise ValueError(f"Target {target.name!r} is already registered.")
    _TARGETS[target.name] = target


def get_target(name: str) -> Target:
    from flagmega.targets import _register_builtin_targets

    _register_builtin_targets()
    try:
        return _TARGETS[name]
    except KeyError as error:
        raise ValueError(f"Unknown FlagMega target {name!r}; available: {sorted(_TARGETS)}") from error


def target_names() -> tuple[str, ...]:
    from flagmega.targets import _register_builtin_targets

    _register_builtin_targets()
    return tuple(sorted(_TARGETS))
