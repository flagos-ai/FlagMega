# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registry of optimize worker execution drivers."""

from __future__ import annotations

import importlib
import os
import re
from importlib import metadata

from flagmega.optimize.core.errors import TaskError
from flagmega.optimize.workers.drivers.base import WorkerDriver
from flagmega.optimize.workers.drivers.codex import CodexWorkerDriver
from flagmega.optimize.workers.drivers.command import CommandWorkerDriver

DRIVER_ENTRYPOINT_GROUP = "flagmega.optimize.worker_drivers"
DRIVER_MODULES_ENV = "FLAGMEGA_OPT_WORKER_DRIVERS"

_DRIVERS: dict[str, WorkerDriver] = {
    "codex": CodexWorkerDriver(),
    "command": CommandWorkerDriver(),
}
_ENTRYPOINTS_LOADED: bool = False
_LOADED_DRIVER_SPECS: set[str] = set()
_BOOTSTRAPPING: bool = False


def register_worker_driver(driver: WorkerDriver) -> None:
    """Register or replace a worker execution driver by action name."""
    _DRIVERS[driver.name] = driver


def _load_driver_spec(spec: str) -> None:
    module_name, sep, attr_name = spec.partition(":")
    try:
        module = importlib.import_module(module_name)
        if sep and attr_name:
            target = getattr(module, attr_name)
            result = target() if callable(target) else target
            if isinstance(result, WorkerDriver):
                register_worker_driver(result)
    except Exception as error:
        raise TaskError(f"failed to load worker driver {spec!r}: {error}") from error


def bootstrap_worker_drivers() -> None:
    """Load external worker driver providers from entry points and env specs.

    Called lazily before validating or resolving worker actions, including in
    freshly spawned detached worker processes (`exec_job`).
    """
    global _ENTRYPOINTS_LOADED, _BOOTSTRAPPING
    if _BOOTSTRAPPING:
        return
    _BOOTSTRAPPING = True
    try:
        if not _ENTRYPOINTS_LOADED:
            for ep in metadata.entry_points(group=DRIVER_ENTRYPOINT_GROUP):
                try:
                    loaded = ep.load()
                    result = loaded() if callable(loaded) else loaded
                except Exception as error:
                    raise TaskError(f"failed to load worker driver entry point {ep.name!r}: {error}") from error
                if isinstance(result, WorkerDriver):
                    register_worker_driver(result)
            _ENTRYPOINTS_LOADED = True
        raw_specs = os.environ.get(DRIVER_MODULES_ENV, "")
        for token in re.split(r"[,;]", raw_specs):
            spec = token.strip()
            if not spec or spec in _LOADED_DRIVER_SPECS:
                continue
            _load_driver_spec(spec)
            _LOADED_DRIVER_SPECS.add(spec)
    finally:
        _BOOTSTRAPPING = False


def registered_worker_actions() -> tuple[str, ...]:
    """Return all registered worker action names."""
    bootstrap_worker_drivers()
    return tuple(_DRIVERS)


def worker_driver_for(action: str) -> WorkerDriver:
    """Resolve the registered ``WorkerDriver`` for ``action``."""
    bootstrap_worker_drivers()
    driver = _DRIVERS.get(action)
    if driver is None:
        raise TaskError(f"unknown job action {action!r}; use one of {', '.join(_DRIVERS)}")
    return driver


__all__ = [
    "DRIVER_ENTRYPOINT_GROUP",
    "DRIVER_MODULES_ENV",
    "CodexWorkerDriver",
    "CommandWorkerDriver",
    "WorkerDriver",
    "bootstrap_worker_drivers",
    "register_worker_driver",
    "registered_worker_actions",
    "worker_driver_for",
]
