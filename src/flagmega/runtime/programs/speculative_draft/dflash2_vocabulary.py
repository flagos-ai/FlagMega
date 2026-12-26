# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""DFlash2 draft prefix state and vocabulary admission."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from flagmega.ir.schemas.states.speculative_verify import MAX_SPECULATIVE_TAP_WINDOW

TAP_LAYERS = (19, 23, 27, 31, 35)

CAPACITY = 2112

WINDOW = MAX_SPECULATIVE_TAP_WINDOW

_COMMIT_CHUNK = 256

BASE_ROWS = 24000

CONTEXT_ROWS = 1024

HEAD_ROWS = 25088

VOCAB_SIZE = 248320

MASK_ID = 248077

@dataclass(frozen=True)
class DFlash2DraftPrefix:
    keys: torch.Tensor
    values: torch.Tensor
    bounds: torch.Tensor
    selector: tuple[torch.Tensor, ...]
    minimum: int
    end: int | None
    vocabulary: tuple[int, ...]
    next_slot: int

class DFlash2VocabMap:
    """Keep the base columns stable and admit unique out-of-base context IDs in FIFO order."""

    def __init__(self, base_ids, *, vocab_size=VOCAB_SIZE, context_slots=CONTEXT_ROWS, prompt_tail=768):
        self.vocab_size = vocab_size
        self.context_slots = context_slots
        self.prompt_tail = min(prompt_tail, context_slots)
        self.base_ids = tuple(base_ids)
        if context_slots < 1 or prompt_tail < 0 or len(set(self.base_ids)) != len(self.base_ids):
            raise ValueError("invalid DFlash2 draft vocabulary")
        for token in self.base_ids:
            self._validate(token)
        self._base = frozenset(self.base_ids)
        self._base_mask = None
        self.reset()

    @classmethod
    def from_file(cls, path):
        lines = Path(path).read_text().splitlines()
        ids = [int(token) for line in lines for token in line.split("#", 1)[0].split()]
        if len(ids) != BASE_ROWS:
            raise ValueError(f"expected {BASE_ROWS} draft vocabulary IDs, got {len(ids)}")
        return cls(ids)

    @property
    def ids(self):
        return [*self.base_ids, *self._ring]

    def _validate(self, token):
        if not isinstance(token, int) or not 0 <= token < self.vocab_size:
            raise ValueError(f"DFlash2 token ID out of range: {token}")

    def reset(self):
        self._ring = [-1] * self.context_slots
        self._context = set()
        self._next = 0

    def note_prompt(self, ids):
        if isinstance(ids, torch.Tensor):
            if (ids.device.type == "cpu" and ids.ndim == 1 and ids.numel() >= 1024
                    and ids.dtype in (torch.int32, torch.int64)):
                return self._note_prompt_array(ids.numpy())
            ids = ids.tolist()
        prompt = list(ids)
        for token in prompt:
            self._validate(token)
        if not self.prompt_tail:
            return []
        missing = set()
        first = 0
        for index in range(len(prompt) - 1, -1, -1):
            token = prompt[index]
            if token in self._base or token in self._context or token in missing:
                continue
            if len(missing) == self.prompt_tail:
                first = index + 1
                break
            missing.add(token)
        changes = []
        for token in prompt[first:]:
            if token in missing:
                changes.append(self.note_token(token))
                missing.remove(token)
        return changes

    def _note_prompt_array(self, prompt):
        invalid = (prompt < 0) | (prompt >= self.vocab_size)
        if invalid.any():
            self._validate(int(prompt[invalid.argmax()]))
        if not self.prompt_tail:
            return []

        if self._base_mask is None:
            self._base_mask = np.zeros(self.vocab_size, dtype=np.bool_)
            self._base_mask[list(self.base_ids)] = True
        excluded = self._base_mask
        if self._context:
            excluded = excluded.copy()
            excluded[list(self._context)] = True
        missing = prompt[~excluded[prompt]]

        # The first extra ID encountered from the right ends the search. Within
        # that suffix, admit IDs in order of their first appearance.
        _, reverse_positions = np.unique(missing[::-1], return_index=True)
        if reverse_positions.size > self.prompt_tail:
            boundary = np.partition(reverse_positions, self.prompt_tail)[self.prompt_tail]
            missing = missing[len(missing) - boundary:]
        _, first = np.unique(missing, return_index=True)
        return [self.note_token(token) for token in missing[np.sort(first)].tolist()]

    def note_token(self, token):
        self._validate(token)
        if token in self._base or token in self._context:
            return None
        slot = self._next
        old = self._ring[slot]
        self._context.discard(old)
        self._context.add(token)
        self._ring[slot] = token
        self._next = (slot + 1) % self.context_slots
        return len(self.base_ids) + slot, old, token

    def _rollback(self, changes):
        for column, old, token in reversed(changes):
            self._context.remove(token)
            if old >= 0:
                self._context.add(old)
            self._next = column - len(self.base_ids)
            self._ring[self._next] = old
