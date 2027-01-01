# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Snapshot sequence prefixes and commit or roll back verified state."""

from flagmega.abi.states.gdn import materialize_gdn_updates
from flagmega.errors import RuntimeContractError
from flagmega.ir.schemas.states.speculative_verify import (
    GDN_TRACE_LAYOUT,
    INDEX_TRACE_LAYOUT,
)
from flagmega.runtime.core.tensor_abi import (
    _torch,
)
from flagmega.runtime.host_staged.state import HostStagedPrefix
from flagmega.runtime.states.composite import _paged_state_values


class SpeculativeTrace:
    """Snapshot sequence prefixes and commit or roll back verified state."""

    def snapshot_prefix(self, state):
        return HostStagedPrefix(
            state.length,
            state.gdn.convolution.to("cpu", copy=True),
            state.gdn.recurrent.to("cpu", copy=True),
            tuple(history.to("cpu", copy=True) for history in state.history),
            tuple(state.context),
        )

    def restore_prefix(self, state, prefix):
        """Restore recurrent state while retaining the valid rows of the live KV caches."""
        if not 0 < prefix.length <= state.length:
            raise RuntimeContractError("Prefix checkpoint is outside the live KV sequence.")
        state.gdn.convolution.copy_(prefix.convolution)
        state.gdn.recurrent.copy_(prefix.recurrent)
        if state.gdn_updates is not None:
            state.gdn_updates.keep(0)
        for history, saved in zip(state.history, prefix.history, strict=True):
            history.copy_(saved)
        state.context[:] = prefix.context
        state.length = prefix.length
        for cache in (state.paged, state.index):
            if cache is None:
                continue
            cache.seq_lens.fill_(prefix.length)
            cache.slot_mapping.fill_(prefix.length - 1)
        state.staged_token = None
        state.staged_token_value = None

    @staticmethod
    def _tensor_guard(values):
        # The optional Torch guard checks all tensor metadata in one native call.
        # The Python ABI check remains authoritative for unsupported tensor kinds.
        try:
            guard = _torch()._C._dynamo.guards.TensorGuards(
                *values, dynamic_dims_sizes=None, dynamic_dims_strides=None,
            )
        except (AttributeError, TypeError, RuntimeError, SystemError):
            return None
        return guard.check

    def _reference_tensors(self, state):
        caches = (
            value for cache in (state.paged, state.index) if cache is not None
            for value in _paged_state_values(cache).values()
        )
        return (
            state.gdn.convolution, state.gdn.recurrent,
            *caches,
            *((state.verify_trace.buffer,) if state.verify_trace is not None else ()), *state.rows,
        )

    @staticmethod
    def _state_reference_values(state):
        gdn = {"convolution": state.gdn.convolution, "recurrent": state.gdn.recurrent}
        values = (gdn, _paged_state_values(state.paged))
        if state.verify_trace is not None:
            gdn.update((name, getattr(state.verify_trace, name)) for name in GDN_TRACE_LAYOUT)
        if state.index is None:
            return values
        index = _paged_state_values(state.index)
        if state.verify_trace is not None:
            index.update((name, getattr(state.verify_trace, name)) for name in INDEX_TRACE_LAYOUT)
        return (*values, index)

    def keep_tokens(self, state, count):
        """Let the next prefill chunk store the state after its first ``count`` tokens; the rest is padding."""
        if not self._kept_rows or not self._kept_rows <= count <= self._tokens:
            raise RuntimeContractError(
                f"A padded chunk keeps between {self._kept_rows} and {self._tokens} tokens of a prefill program."
            )
        if count == state.kept_tokens:
            return
        torch = _torch()
        state.kept_rows.copy_(torch.arange(count - self._kept_rows, count, dtype=state.kept_rows.dtype))
        state.gate_padding.zero_()
        state.gate_padding[count:] = -1e4
        state.kept_tokens = count

    def rollback(self, state, accepted):
        """After a verify step, keep only its first ``accepted`` tokens (1 <= accepted <= T)."""
        tokens = self._tokens
        if not 1 <= accepted <= tokens:
            raise RuntimeContractError("A verify step keeps between one and all of its tokens.")
        if state.kept_tokens is not None and accepted != state.kept_tokens:
            raise RuntimeContractError(
                "A prefill chunk is cut back to the tokens that keep_tokens named before it ran."
            )
        if accepted == tokens:
            return
        if state.kept_tokens is None:
            slot = state.token_states[accepted - 1]
            state.gdn.convolution.copy_(slot.convolution)
            state.gdn_updates.keep(accepted)
            for history, steps in zip(state.history, state.history_steps, strict=True):
                history.copy_(steps.reshape(tokens - 1, *history.shape)[accepted - 1])
        state.length -= tokens - accepted
        before, step = state.step_context
        state.context[:] = [*before, *step[:accepted]][-len(before):] if before else []
        for cache in (state.paged, state.index):
            if cache is None:
                continue
            cache.seq_lens.fill_(state.length)
            cache.slot_mapping.fill_(state.length - 1)

    def materialize(self, state):
        """Apply the last verify step's kept updates, so that other modules can continue from ``state``."""
        if state.gdn_updates is not None:
            materialize_gdn_updates(state.gdn.recurrent, state.gdn_updates)
