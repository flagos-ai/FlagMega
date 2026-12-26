# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Storage and prefix records for host-staged execution."""

from dataclasses import dataclass, field
from typing import Any

from flagmega.runtime.states.recurrent import GatedDeltaNetState


@dataclass(frozen=True)
class HostStagedPrefix:
    """Non-paged state for one retained prefix of the live KV allocation."""

    length: int
    convolution: Any
    recurrent: Any
    history: tuple[Any, ...]
    context: tuple[int, ...]

@dataclass
class HostStagedDecodeState:
    gdn: GatedDeltaNetState
    paged: object
    index: object
    history: tuple
    next_history: tuple
    context: list[int]
    length: int = 0
    rows: tuple = ()
    pinned_rows: tuple = ()
    pinned_bytes: tuple = ()
    graph_input_ids: object = None
    graph_next_token: object = None
    staging_complete: object = None
    row_slab: object = None
    pinned_row_slab: object = None
    slab_rows: tuple = ()
    slab_row_pointers: tuple = ()
    pinned_next_token: object = None
    staged_token: tuple | None = None
    staged_token_value: int | None = None
    binding_template: dict = field(default_factory=dict, repr=False)
    reference_values: tuple = field(default=(), repr=False)
    prefill_staging: tuple | None = field(default=None, repr=False)
    packed_q8_staging: Any = field(default=None, repr=False)
    alternate_staging: tuple | None = field(default=None, repr=False)
    token_states: tuple = ()
    gdn_updates: object = None
    history_steps: tuple = ()
    step_context: tuple = ((), ())
    kept_rows: object = None
    gate_padding: object = None
    kept_tokens: int | None = None
    hidden_streams: object = None
    dflash_taps: object = None
    use_alternate_staging: bool = False
    vmm_paged: object = field(default=None, repr=False)
    vmm_index: object = field(default=None, repr=False)
    vmm_initial_bytes: tuple[int, int] = (0, 0)
    kv_mapped_tokens: int = 0
    dflash_outputs: tuple = ()
    history_swapped: bool = False
    verify_buffers: object = field(default=None, repr=False)
    verify_transactions: dict = field(default_factory=dict, repr=False)
    verify_trace: object = field(default=None, repr=False)

    def close(self, *, return_page=None) -> None:
        """Release any owned VMM KV buffers and drop tensor references."""
        self.reference_values = ()
        self.binding_template = None
        self.verify_buffers = None
        self.verify_transactions.clear()
        self.verify_trace = None
        self.dflash_outputs = ()
        self.paged = None
        self.index = None
        if self.vmm_paged is not None:
            self.vmm_paged.close(return_page=return_page)
            self.vmm_paged = None
        if self.vmm_index is not None:
            self.vmm_index.close(return_page=return_page)
            self.vmm_index = None
        self.kv_mapped_tokens = 0
