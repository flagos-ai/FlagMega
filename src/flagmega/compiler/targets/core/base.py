# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registry of target plugins by hardware profile name."""

from __future__ import annotations

from flagmega.contracts.target import Target as Target

_TARGETS: dict[str, Target] = {}


def register_target(target: Target) -> None:
    if target.hardware.target_name in _TARGETS:
        raise ValueError(f"Target {target.hardware.target_name!r} is already registered.")
    _TARGETS[target.hardware.target_name] = target


def get_target(name: str) -> Target:
    from flagmega.compiler.targets import _register_builtin_targets

    _register_builtin_targets()
    try:
        return _TARGETS[name]
    except KeyError as error:
        raise ValueError(f"Unknown FlagMega target {name!r}; available: {sorted(_TARGETS)}") from error


def target_names() -> tuple[str, ...]:
    from flagmega.compiler.targets import _register_builtin_targets

    _register_builtin_targets()
    return tuple(sorted(_TARGETS))
