# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device- and model-agnostic vocabulary shortlist and candidate selector walk."""

from __future__ import annotations

from pathlib import Path

import torch


class VocabShortlist:
    """Fixed base shortlist plus a FIFO ring of recent request tokens.

    All dimensions (``vocab_size``, ``base_rows``, ``context_slots``) are derived
    from the supplied base token list and model config — zero hardcoded model constants.
    """

    def __init__(
        self,
        base_ids,
        *,
        vocab_size: int,
        context_slots: int = 1024,
        prompt_tail: int = 256,
    ) -> None:
        self.base_ids = tuple(int(token) for token in base_ids)
        if not self.base_ids or len(set(self.base_ids)) != len(self.base_ids):
            raise ValueError("Shortlist base_ids must be non-empty and unique.")
        if any(token < 0 or token >= vocab_size for token in self.base_ids):
            raise ValueError(f"Shortlist token id out of range [0, {vocab_size}).")
        if context_slots < 0:
            raise ValueError("context_slots must be non-negative.")
        self.vocab_size = int(vocab_size)
        self.base_rows = len(self.base_ids)
        self.context_slots = int(context_slots)
        self.head_rows = self.base_rows + self.context_slots
        self.prompt_tail = int(prompt_tail)
        self._base_col = [-1] * self.vocab_size
        for column, token in enumerate(self.base_ids):
            self._base_col[token] = column
        self.col_of = list(self._base_col)
        self.tokens = list(self.base_ids) + [-1] * self.context_slots
        self._cursor = 0
        self._active_context: list[int] = []

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        vocab_size: int,
        context_slots: int = 1024,
        prompt_tail: int = 256,
    ) -> VocabShortlist:
        tokens = [
            int(tok)
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if (stripped := line.split("#", 1)[0].strip())
            for tok in stripped.replace(",", " ").split()
        ]
        return cls(tokens, vocab_size=vocab_size, context_slots=context_slots, prompt_tail=prompt_tail)

    def reset(self) -> list[tuple[int, int, int]]:
        cleared: list[tuple[int, int, int]] = []
        for slot in self._active_context:
            old = self.tokens[slot]
            if old >= 0:
                self.col_of[old] = -1
                self.tokens[slot] = -1
                cleared.append((slot, old, -1))
        self._active_context.clear()
        self._cursor = 0
        return cleared

    def _admit_one(self, token: int) -> tuple[int, int, int] | None:
        if not 0 <= token < self.vocab_size or self.col_of[token] >= 0 or self.context_slots == 0:
            return None
        slot = self.base_rows + self._cursor
        self._cursor = (self._cursor + 1) % self.context_slots
        old = self.tokens[slot]
        if old >= 0:
            self.col_of[old] = -1
        else:
            self._active_context.append(slot)
        self.tokens[slot] = token
        self.col_of[token] = slot
        return (slot, old, token)

    def note_token(self, token_id: int) -> list[tuple[int, int, int]]:
        update = self._admit_one(int(token_id))
        return [] if update is None else [update]

    def note_prompt(self, tokens) -> list[tuple[int, int, int]]:
        if isinstance(tokens, torch.Tensor):
            tail = tokens[-self.prompt_tail:].tolist() if self.prompt_tail > 0 else tokens.tolist()
        else:
            seq = list(tokens)
            tail = seq[-self.prompt_tail:] if self.prompt_tail > 0 else seq
        updates: list[tuple[int, int, int]] = []
        for token in tail:
            update = self._admit_one(int(token))
            if update is not None:
                updates.append(update)
        return updates

    def active_token_ids(self) -> list[int]:
        return [token for token in self.tokens if token >= 0]


DFlash2VocabMap = VocabShortlist


def candidate_selector_walk_torch(
    anchor: int,
    candidate_ids: torch.Tensor,
    candidate_logits: torch.Tensor,
    selector_hidden: torch.Tensor,
    pred_codebook: torch.Tensor,
    succ_codebook: torch.Tensor,
) -> tuple[list[int], list[float]]:
    """Device-agnostic sequential autoregressive candidate selector walk.

    Matches the exact scoring equation of the SM120 selector kernel:
        score[p, k] = candidate_logits[p, k] + <pred[prev] * selector_hidden[p], succ[cand_ids[p, k]]>
    with left tie-breaking argmax and softmax confidence for the chosen candidate.
    """
    steps = int(candidate_ids.shape[0])
    device = candidate_logits.device
    prev = int(anchor)
    chosen: list[int] = []
    confidences: list[float] = []
    hidden_f = selector_hidden.to(device=device, dtype=torch.float32)
    logits_f = candidate_logits.to(device=device, dtype=torch.float32)
    valid_all = candidate_ids >= 0
    has_invalid = not bool(valid_all.all().item())
    safe_all = (torch.where(valid_all, candidate_ids, 0) if has_invalid else candidate_ids).to(
        device=succ_codebook.device, dtype=torch.int64,
    )
    # Single batched gather across all steps x K candidates.
    succ_all = succ_codebook.index_select(0, safe_all.reshape(-1)).reshape(
        steps, int(candidate_ids.shape[1]), int(succ_codebook.shape[1]),
    ).to(device=device, dtype=torch.float32)
    ids_list = candidate_ids.tolist()

    for step in range(steps):
        pred_vec = pred_codebook[prev].to(device=device, dtype=torch.float32)
        scores = logits_f[step] + torch.mv(succ_all[step], pred_vec * hidden_f[step])
        if has_invalid:
            scores = scores.masked_fill(~valid_all[step], float("-inf"))
        pick = int(torch.argmax(scores).item())
        prev = int(ids_list[step][pick])
        chosen.append(prev)
        max_score = scores[pick]
        denom = torch.exp(scores - max_score).sum()
        confidences.append(float((1.0 / denom).item()))

    return chosen, confidences
