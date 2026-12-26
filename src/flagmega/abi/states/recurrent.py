# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Common ABI for slot-bound convolution and recurrent state pools."""

from dataclasses import replace
from typing import Protocol

from flagmega.abi.states.ragged import query_ranges
from flagmega.errors import EvaluationError


class RecurrentStateABI(Protocol):
    """State shared by recurrent and convolution steps over a packed token batch."""

    def bind_batch(self, *, state_slots, query_start_loc) -> "RecurrentStateABI": ...
    def sequence_ranges(self, tokens: int): ...
    def slot_view(self, slot: int) -> "RecurrentStateABI": ...
    def tensor_fields(self) -> dict: ...
    def validate(self) -> None: ...


class RecurrentStatePool:
    """Implement batch binding and slot views without prescribing the field packing."""

    def bind_batch(self, *, state_slots, query_start_loc):
        if not self.config.is_ragged:
            raise EvaluationError("Binding a recurrent batch requires a ragged state configuration.")
        state = replace(self, state_slots=state_slots, query_start_loc=query_start_loc)
        state.validate()
        return state

    def sequence_ranges(self, tokens):
        self.validate()
        if self.state_slots is None:
            raise EvaluationError("Recurrent state must be bound to a sequence batch.")
        ranges = query_ranges(self.query_start_loc, self.state_slots.numel(), tokens)
        return tuple(zip(self.state_slots.tolist(), ranges, strict=True))

    def slot_view(self, slot: int):
        if not self.config.is_ragged or type(slot) is not int or not 0 <= slot < self.config.max_state_slots:
            raise EvaluationError("Recurrent slot is outside the state pool.")
        config = replace(self.config, max_state_slots=None, max_num_seqs=None, num_seqs=None)
        return replace(
            self, convolution=self.convolution[:, slot], recurrent=self.recurrent[:, slot],
            config=config, state_slots=None, query_start_loc=None,
        )

    def clone(self):
        return replace(self, **{name: tensor.clone() if tensor is not None else None
                                for name, tensor in self.tensor_fields().items()})
