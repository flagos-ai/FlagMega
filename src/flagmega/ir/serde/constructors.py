# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Scoped replacements for retired Python checkpoint constructors."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial

_active = ContextVar("checkpoint_constructor_migration", default=False)
_migrations: dict[str, Callable] = {}
_loader: Callable[[str], Callable | None] | None = None


def register_constructor_migrations(names: tuple[str, ...], construct: Callable, *, aliases=None) -> None:
    for name, operation in ({name: name for name in names} | (aliases or {})).items():
        if name in _migrations:
            raise ValueError(f"Checkpoint constructor {name!r} already has a replacement.")
        _migrations[name] = partial(construct, operation)


def register_constructor_loader(loader: Callable[[str], Callable | None]) -> None:
    global _loader
    _loader = loader


def checkpoint_constructor(op: str, *, compatibility_surface: bool = False) -> Callable | None:
    if not compatibility_surface and not _active.get():
        return None
    migration = _migrations.get(op)
    return _loader(op) if migration is None and _loader is not None else migration


@contextmanager
def migrate_checkpoint_constructors() -> Iterator[None]:
    token = _active.set(True)
    try:
        yield
    finally:
        _active.reset(token)
