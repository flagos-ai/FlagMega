# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

from flagmega.runtime.memory.host_tables import ngram_hash as host_staging


def test_batched_ngram_rows_match_decode_across_chunks():
    config = {
        "eos": 7,
        "multipliers": (2**63 - 1, -0x58110AAE76BFE88B, 5),
        "sizes": (17, 23, 31, 37),
        "offsets": (0, 17, 40, 71),
        "heads_per_ngram": 2,
    }
    context = [5, 7]
    tokens = [6, 1, 7, 2, 3, 4, 7, 7, 5]
    expected = []
    history = context[:]
    for token in tokens:
        expected.append(host_staging.ngram_rows(token, history, **config))
        history = [*history[1:], token]

    first = host_staging.ngram_rows_batch(torch.tensor(tokens[:4]), context, **config)
    second = host_staging.ngram_rows_batch(torch.tensor(tokens[4:]), tokens[2:4], **config)
    assert torch.cat((first, second)).tolist() == expected
