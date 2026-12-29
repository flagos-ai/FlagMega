# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the generic DFlash2 shortlist, candidate selector walk, and compiled runtime."""

from __future__ import annotations

import pytest
import torch

from flagmega.serving.speculative import (
    DFlash2VocabMap,
    VocabShortlist,
    candidate_selector_walk_torch,
)


def test_vocab_map_keeps_base_rows_and_evicts_context_fifo():
    vocab = DFlash2VocabMap([0, 1], vocab_size=20, context_slots=3, prompt_tail=2)
    assert vocab.note_prompt([5, 6, 7, 1]) == [(2, -1, 7)]
    assert vocab.note_token(8) == [(3, -1, 8)]
    assert vocab.note_token(9) == [(4, -1, 9)]
    assert vocab.note_token(10) == [(2, 7, 10)]
    assert vocab.col_of[7] == -1 and vocab.col_of[10] == 2
    assert vocab.tokens == [0, 1, 10, 8, 9]
    assert vocab.reset() == [(2, 10, -1), (3, 8, -1), (4, 9, -1)]
    assert vocab.tokens == [0, 1, -1, -1, -1] and vocab.col_of[10] == -1


def test_vocab_map_from_file_and_deduplicates_tokens(tmp_path):
    vocab_file = tmp_path / "draft_vocab.txt"
    vocab_file.write_text("0\n1\n2\n", encoding="utf-8")
    vocab = VocabShortlist.from_file(vocab_file, vocab_size=20, context_slots=3, prompt_tail=8)
    assert vocab.base_ids == (0, 1, 2)
    assert vocab.base_rows == 3
    assert vocab.head_rows == 6
    assert vocab.note_prompt([2, 5, 5, 6]) == [(3, -1, 5), (4, -1, 6)]
    assert vocab.note_token(5) == []
    assert vocab.note_token(7) == [(5, -1, 7)]
    assert vocab.note_token(8) == [(3, 5, 8)]
    assert vocab.active_token_ids() == [0, 1, 2, 8, 6, 7]


def test_vocab_map_tensor_prompt_matches_list_prompt():
    options = dict(vocab_size=20, context_slots=3, prompt_tail=5)
    reference = DFlash2VocabMap([0, 1], **options)
    tensor_path = DFlash2VocabMap([0, 1], **options)
    tokens = [4, 5, 1, 6, 7, 6, 8, 9]
    assert tensor_path.note_prompt(torch.tensor(tokens)) == reference.note_prompt(tokens)
    assert tensor_path.tokens == reference.tokens
    assert tensor_path.col_of == reference.col_of


def test_vocab_map_rejects_invalid_base_ids():
    with pytest.raises(ValueError):
        VocabShortlist([], vocab_size=10)
    with pytest.raises(ValueError):
        VocabShortlist([1, 1], vocab_size=10)
    with pytest.raises(ValueError):
        VocabShortlist([10], vocab_size=10)


def test_candidate_selector_walk_torch_matches_exact_scoring_and_confidence():
    anchor = 0
    cand_ids = torch.arange(8, dtype=torch.int32).repeat(3, 1)
    cand_ids[:, -1] = -1
    cand_logits = torch.linspace(4.0, -3.0, 8).repeat(3, 1)
    cand_logits[:, -1] = float("-inf")
    pred = torch.ones((8, 4), dtype=torch.bfloat16)
    succ = torch.zeros((8, 4), dtype=torch.bfloat16)
    succ[2] = 2.0
    sel_hidden = torch.ones((3, 4), dtype=torch.bfloat16)

    chosen, confs = candidate_selector_walk_torch(anchor, cand_ids, cand_logits, sel_hidden, pred, succ)
    assert chosen == [2, 2, 2]
    expected_scores = cand_logits.clone()
    expected_scores[:, 2] += 8.0
    expected_conf = expected_scores.softmax(dim=1)[:, 2].tolist()
    torch.testing.assert_close(torch.tensor(confs), torch.tensor(expected_conf), atol=1e-5, rtol=1e-5)
