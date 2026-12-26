# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Map token histories to n-gram table rows."""

from collections.abc import Sequence

from flagmega.runtime.entries.tensor_abi import (
    _torch,
)


def ngram_rows(token, context, *, eos, multipliers, sizes, offsets, heads_per_ngram):
    """Return global row numbers using signed int64 hash arithmetic and EOS padding."""
    sign_bit = 1 << 63
    mask = (1 << 64) - 1
    mixed = token * multipliers[0]
    rows = []
    boundary = False
    for position, previous in enumerate(reversed(context), start=1):
        boundary = boundary or previous == eos
        mixed ^= (eos if boundary else previous) * multipliers[position]
        # Truncating after XOR preserves the low 64 bits of each product.
        signed = ((mixed + sign_bit) & mask) - sign_bit
        begin = (position - 1) * heads_per_ngram
        end = begin + heads_per_ngram
        rows.extend([signed % sizes[i] + offsets[i] for i in range(begin, end)])
    return rows

def ngram_rows_batch(tokens, context, *, eos, multipliers, sizes, offsets, heads_per_ngram):
    """Vectorize independent token hashes while preserving sequential EOS boundaries."""
    torch = _torch()
    width = len(context)
    sequence = torch.cat((tokens.new_tensor(context), tokens))
    mixed = tokens * multipliers[0]
    boundary = torch.zeros_like(tokens, dtype=torch.bool)
    rows = []
    for distance in range(1, width + 1):
        previous = sequence[width - distance:width - distance + tokens.numel()]
        boundary |= previous == eos
        mixed = mixed ^ (torch.where(boundary, eos, previous) * multipliers[distance])
        begin = (distance - 1) * heads_per_ngram
        end = begin + heads_per_ngram
        rows.append(mixed[:, None] % tokens.new_tensor(sizes[begin:end]) + tokens.new_tensor(offsets[begin:end]))
    return torch.cat(rows, dim=1)


def gguf_ngram_rows(
    token: int,
    context: Sequence[int],
    *,
    eos: int,
    multipliers: Sequence[int],
    sizes: Sequence[int],
    offsets: Sequence[int],
    heads_per_ngram: int,
) -> list[int]:
    """Compute global PLE table row indices using hashed n-gram rolling context."""
    mask64 = (1 << 64) - 1
    n_gram = len(multipliers)
    ctx = [int(token)]
    cut = False
    for s in range(1, n_gram):
        prev_idx = len(context) - s
        prev_tok = int(context[prev_idx]) if prev_idx >= 0 else -1
        if cut or prev_tok < 0 or prev_tok == eos:
            cut = True
            ctx.append(int(eos))
        else:
            ctx.append(prev_tok)
    rows: list[int] = []
    mixed = (ctx[0] * int(multipliers[0])) & mask64
    for n in range(2, n_gram + 1):
        mixed = (mixed ^ ((ctx[n - 1] * int(multipliers[n - 1])) & mask64)) & mask64
        base = (n - 2) * heads_per_ngram
        for g in range(heads_per_ngram):
            h_i = base + g
            rows.append(int(mixed % int(sizes[h_i]) + int(offsets[h_i])))
    return rows
