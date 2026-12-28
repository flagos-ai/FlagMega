# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pluggable execution extension hooks for generic call-graph runtimes."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext


class CallGraphExtension:
    """Base protocol for optional call-graph runtime extensions (e.g. expert offload)."""

    name: str = ""

    def validate_load_options(self, runtime, *, workspace) -> None:
        pass

    def is_managed_pool(self, pool: Mapping[str, object]) -> bool:
        return False

    def wrap_load(self, runtime, load_fn, device, shared_rdata, workspace, workspace_pools, shared_state):
        return load_fn(device, shared_rdata, workspace, workspace_pools, shared_state)

    def load_pools(self, runtime, device, shared_state) -> dict[str, object]:
        return {}

    def prepare(self, runtime, external_arguments: tuple[object, ...]) -> None:
        runtime._prepare_backend(external_arguments)

    def launch(self, runtime, external_arguments: tuple[object, ...], *, stream=None, capture_graph=True) -> None:
        if capture_graph and runtime._step_graph_compatible and runtime._replay_step_graph(external_arguments, stream):
            return
        runtime._enqueue_external(external_arguments, stream=stream)

    def skip_validation_on_enqueue(self, runtime) -> bool:
        return False

    def validate_external_argument(self, runtime, index: int, descriptor: Mapping[str, object], value, spans) -> None:
        pass

    def finalize_external_validation(self, runtime, spans) -> None:
        pass

    def capture_guard(self, runtime):
        return nullcontext()

    def graph_lock(self, runtime):
        return runtime._step_graph_lock

    def sync_before_clear_graphs(self, runtime) -> bool:
        return False

    def close(self, runtime, close_fn, *, synchronize: bool = True):
        return close_fn(synchronize=synchronize)

    def release(self, runtime) -> None:
        pass


ExtensionFactory = Callable[[object], CallGraphExtension | None]
SharedStateFactory = Callable[[Mapping[str, object]], tuple[str, object] | None]
AdapterValidator = Callable[[object, Mapping[str, object], object], None]

_EXTENSION_FACTORIES: list[ExtensionFactory] = []
_SHARED_STATE_FACTORIES: list[SharedStateFactory] = []
_ADAPTER_VALIDATORS: list[AdapterValidator] = []
_DEFAULTS_LOADED = False


def register_call_graph_extension(
    factory: ExtensionFactory,
    *,
    shared_state_factory: SharedStateFactory | None = None,
    adapter_validator: AdapterValidator | None = None,
) -> None:
    if factory not in _EXTENSION_FACTORIES:
        _EXTENSION_FACTORIES.append(factory)
    if shared_state_factory is not None and shared_state_factory not in _SHARED_STATE_FACTORIES:
        _SHARED_STATE_FACTORIES.append(shared_state_factory)
    if adapter_validator is not None and adapter_validator not in _ADAPTER_VALIDATORS:
        _ADAPTER_VALIDATORS.append(adapter_validator)


def _ensure_builtin_extensions() -> None:
    global _DEFAULTS_LOADED
    if _DEFAULTS_LOADED:
        return
    _DEFAULTS_LOADED = True
    from flagmega.runtime.offload.runtime_extension import register_expert_bank_extension

    register_expert_bank_extension()


def build_call_graph_extension(runtime) -> CallGraphExtension | None:
    _ensure_builtin_extensions()
    for factory in _EXTENSION_FACTORIES:
        extension = factory(runtime)
        if extension is not None:
            return extension
    return None


def create_shared_extension_state(manifest: Mapping[str, object]) -> dict[str, object]:
    _ensure_builtin_extensions()
    shared: dict[str, object] = {}
    for factory in _SHARED_STATE_FACTORIES:
        entry = factory(manifest)
        if entry is not None:
            key, value = entry
            shared[key] = value
    return shared


def shared_extension_manifest_entries(manifest: Mapping[str, object]) -> dict[str, object]:
    _ensure_builtin_extensions()
    entries: dict[str, object] = {}
    for factory in _SHARED_STATE_FACTORIES:
        entry = factory(manifest)
        if entry is not None:
            key, _ = entry
            if key in manifest:
                entries[key] = manifest[key]
    return entries


def validate_extension_adapters(ir_module, manifest: Mapping[str, object], adapter) -> None:
    _ensure_builtin_extensions()
    for validator in _ADAPTER_VALIDATORS:
        validator(ir_module, manifest, adapter)


__all__ = [
    "CallGraphExtension",
    "build_call_graph_extension",
    "create_shared_extension_state",
    "register_call_graph_extension",
    "shared_extension_manifest_entries",
    "validate_extension_adapters",
]
