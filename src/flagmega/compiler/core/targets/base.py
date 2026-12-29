# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registry of target plugins by hardware profile name."""

from __future__ import annotations

from flagmega.contracts.target import Target as Target

_TARGETS: dict[str, Target] = {}
_BUILTIN_TARGET_CLASSES: list[type[Target]] = []


def register_builtin_target(cls: type[Target]) -> type[Target]:
    """Class decorator marking a built-in target plugin for automatic discovery."""
    if cls not in _BUILTIN_TARGET_CLASSES:
        _BUILTIN_TARGET_CLASSES.append(cls)
    return cls


def registered_builtin_target_classes() -> tuple[type[Target], ...]:
    """Return built-in target classes registered via ``@register_builtin_target``."""
    return tuple(_BUILTIN_TARGET_CLASSES)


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


__all__ = [
    "Target",
    "get_target",
    "register_builtin_target",
    "register_target",
    "registered_builtin_target_classes",
    "target_names",
]
