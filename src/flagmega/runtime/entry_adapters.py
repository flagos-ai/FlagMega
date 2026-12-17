# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select an entry interface by the structural TIR ABI."""

from flagmega.runtime.backends.triton_runtime import TritonCallGraphRuntime
from flagmega.runtime.composite_entry import CompositeModelEntry
from flagmega.runtime.entry_selection import (
    _is_host_staged_decode_entry as _is_host_staged_decode_entry,
)
from flagmega.runtime.entry_selection import (
    entry_interface as entry_interface,
)
from flagmega.runtime.host_staging import HostStagedDecodeEntry
from flagmega.runtime.paged_entries import PagedAttentionLayerEntry, PagedAttentionModelEntry
from flagmega.runtime.tensor_entries import GatedDeltaNetEntry, SingleTensorEntry


class GeneratedTirSingleTensorModule(SingleTensorEntry, TritonCallGraphRuntime):
    pass


class GeneratedTirGatedDeltaNetModule(GatedDeltaNetEntry, TritonCallGraphRuntime):
    pass


class GeneratedTirPagedAttentionLayerModule(PagedAttentionLayerEntry, TritonCallGraphRuntime):
    pass


class GeneratedTirPagedAttentionModelModule(PagedAttentionModelEntry, TritonCallGraphRuntime):
    pass


class GeneratedTirCompositeModelModule(CompositeModelEntry, TritonCallGraphRuntime):
    pass


class GeneratedHostStagedDecodeModule(HostStagedDecodeEntry, TritonCallGraphRuntime):
    pass


def tir_runtime_type(ir_module):
    entry = entry_interface(ir_module)
    if entry is None:
        return TritonCallGraphRuntime
    if entry is HostStagedDecodeEntry:
        return GeneratedHostStagedDecodeModule
    return {
        SingleTensorEntry: GeneratedTirSingleTensorModule,
        GatedDeltaNetEntry: GeneratedTirGatedDeltaNetModule,
        PagedAttentionLayerEntry: GeneratedTirPagedAttentionLayerModule,
        PagedAttentionModelEntry: GeneratedTirPagedAttentionModelModule,
        CompositeModelEntry: GeneratedTirCompositeModelModule,
    }[entry]
