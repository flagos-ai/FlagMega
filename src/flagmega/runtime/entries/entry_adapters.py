# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select an entry interface by the structural TIR ABI."""

from __future__ import annotations

from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime
from flagmega.runtime.entries.composite_entry import CompositeModelEntry
from flagmega.runtime.entries.entry_selection import entry_interface as entry_interface
from flagmega.runtime.entries.paged_entries import (
    PagedAttentionLayerEntry,
    PagedAttentionModelEntry,
    PagedAttentionPrefillEntry,
)
from flagmega.runtime.entries.tensor_entries import GatedDeltaNetEntry, SingleTensorEntry


class GeneratedTirSingleTensorModule(SingleTensorEntry, TritonCallGraphRuntime):
    pass


class GeneratedTirGatedDeltaNetModule(GatedDeltaNetEntry, TritonCallGraphRuntime):
    pass


class GeneratedTirPagedAttentionLayerModule(PagedAttentionLayerEntry, TritonCallGraphRuntime):
    pass


class GeneratedTirPagedAttentionModelModule(PagedAttentionModelEntry, TritonCallGraphRuntime):
    pass


class GeneratedTirPagedAttentionPrefillModule(PagedAttentionPrefillEntry, TritonCallGraphRuntime):
    pass


class GeneratedTirCompositeModelModule(CompositeModelEntry, TritonCallGraphRuntime):
    pass


_REGISTERED_TRITON_ADAPTERS: dict[type, object] = {
    SingleTensorEntry: lambda: GeneratedTirSingleTensorModule,
    GatedDeltaNetEntry: lambda: GeneratedTirGatedDeltaNetModule,
    PagedAttentionLayerEntry: lambda: GeneratedTirPagedAttentionLayerModule,
    PagedAttentionModelEntry: lambda: GeneratedTirPagedAttentionModelModule,
    PagedAttentionPrefillEntry: lambda: GeneratedTirPagedAttentionPrefillModule,
    CompositeModelEntry: lambda: GeneratedTirCompositeModelModule,
}
_DYNAMIC_TRITON_ADAPTERS: dict[type, type] = {}


def register_triton_entry_adapter(entry_cls: type, adapter_cls: type) -> None:
    _REGISTERED_TRITON_ADAPTERS[entry_cls] = adapter_cls


def tir_runtime_type(ir_module):
    entry = entry_interface(ir_module)
    if entry is None:
        return TritonCallGraphRuntime
    registered = _REGISTERED_TRITON_ADAPTERS.get(entry)
    if registered is not None:
        return registered if isinstance(registered, type) else registered()
    cached = _DYNAMIC_TRITON_ADAPTERS.get(entry)
    if cached is None:
        adapter_name = entry.__name__.removesuffix("Entry")
        cached = type(f"GeneratedTir{adapter_name}Module", (entry, TritonCallGraphRuntime), {})
        _DYNAMIC_TRITON_ADAPTERS[entry] = cached
    return cached
