# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The serialized ticket bank elects one final CTA at integer wrap."""

import random

import pytest

from flagmega.ir.metax_ticket_layout import HEAD_EPOCH, HEAD_EXTRA_CREDITS, HEAD_PARTICIPANTS, validate_layout


@pytest.mark.parametrize('boundary', [2**31, 2**32])
@pytest.mark.parametrize('credits', [
    [1] * 2, [1] * 4, [1] * 8, [1] * 32, [1] * 256,
    [2] * HEAD_EXTRA_CREDITS + [1] * (HEAD_PARTICIPANTS - HEAD_EXTRA_CREDITS),
])
def test_last_arriver_at_word_wrap(boundary, credits):
    validate_layout()
    credits = list(credits)
    random.Random(137).shuffle(credits)
    epoch = sum(credits)
    assert epoch in (2, 4, 8, 32, 256, HEAD_EPOCH)
    word = boundary - epoch
    winners = []
    for index, credit in enumerate(credits):
        word = (word + credit) & (2**32 - 1)
        if word & (epoch - 1) == 0:
            winners.append(index)
    assert winners == [len(credits) - 1]
