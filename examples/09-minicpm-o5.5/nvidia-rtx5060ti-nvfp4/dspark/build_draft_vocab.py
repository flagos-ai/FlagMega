#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a DSpark shortlist from the MiniCPM-o 5.5 tokenizer's BPE merge ranks."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from unicodedata import name

import torch

TOKENIZER = Path("/mnt/home-nas/resource/ml/models/MiniCPM-o-5_5-tokenizer")
OUTPUT = Path("/mnt/home-nas/resource/ml/flagmega-minicpm-o55-local/draft_vocab_32k.pt")
VOCAB_SIZE = 248168
ASCII_CORE = re.compile(r"[\x20-\x7e]{1,4}\Z")
CJK = re.compile(r"[\u3400-\u9fff]")
ENGLISH_STOP = 92000
PREFIX_96K = 90000
LATE_ENGLISH = range(64700, 88001)


def _byte_decoder():
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    remaining = [byte for byte in range(256) if byte not in printable]
    return {chr(code): byte for code, byte in zip(
        [*printable, *range(256, 256 + len(remaining))], [*printable, *remaining], strict=True,
    )}


def _decode(token, decoder):
    try:
        return bytes(decoder[ch] for ch in token).decode()
    except (UnicodeDecodeError, KeyError):
        return ""


def _ranked_tokens(model):
    vocab = model["vocab"]
    decoder = _byte_decoder()
    byte_ids = sorted(idx for token, idx in vocab.items() if len(token) == 1 and token in decoder)
    merges = {}
    for merge in model["merges"]:
        left, right = merge.split(" ", 1) if isinstance(merge, str) else merge
        token = left + right
        if token in vocab:
            merges.setdefault(vocab[token], token)
    for token, idx in sorted(vocab.items(), key=lambda item: item[1]):
        merges.setdefault(idx, token)
    decoded = {idx: _decode(token, decoder) for idx, token in merges.items()}
    ranks = {idx: rank for rank, idx in enumerate(merges)}
    ranked = sorted(merges, key=lambda idx: (
        ranks[idx] // 1024, not ASCII_CORE.fullmatch(decoded[idx]), ranks[idx],
    ))
    return list(dict.fromkeys([*byte_ids, *ranked])), set(byte_ids), decoded


def _latin(text):
    return bool(text) and all(char.isascii() or name(char, "").startswith("LATIN ") for char in text)


def shortlist(tokenizer, size, frequencies=None):
    model = tokenizer["model"]
    if model["type"] != "BPE" or not 256 <= size <= len(model["vocab"]):
        raise ValueError("Expected a BPE tokenizer and a shortlist size between 256 and its vocabulary size.")
    ranked, byte_ids, decoded = _ranked_tokens(model)
    frequencies = frequencies or {}
    if frequencies:
        ranked.sort(key=lambda idx: -frequencies.get(idx, 0))
    selected = set(byte_ids)
    if size == 98304:
        prefix = set(range(PREFIX_96K))
        if not prefix.issubset(decoded):
            raise ValueError("The 96K profile requires all tokenizer IDs below 90,000.")
        multilingual = [idx for idx in ranked if idx >= PREFIX_96K and decoded[idx] and not _latin(decoded[idx])]
        tail_count = size - len(prefix)
        if len(multilingual) < tail_count:
            raise ValueError("The tokenizer has too few multilingual tokens for the 96K profile.")
        selected = prefix | set(multilingual[:tail_count])
    elif size == 65536:
        latin = [idx for idx in ranked if idx < ENGLISH_STOP and _latin(decoded[idx])]
        selected.update(idx for idx in latin if idx in LATE_ENGLISH)
        selected.update(idx for idx in ranked if frequencies.get(idx, 0) and idx < ENGLISH_STOP)
        cjk = [idx for idx in ranked if CJK.search(decoded[idx]) and idx not in selected]
        selected.update(cjk[:4096])
        for idx in latin:
            if len(selected) >= size:
                break
            selected.add(idx)
    else:
        for pattern in (ASCII_CORE, CJK):
            reserve = min(size // 32, (size - len(selected)) // 2)
            selected.update([idx for idx in ranked if idx not in selected and pattern.fullmatch(decoded[idx])][:reserve])
    for idx in ranked:
        if len(selected) >= size:
            break
        selected.add(idx)
    return torch.tensor([idx for idx in ranked if idx in selected], dtype=torch.int32)


def coverage(ids, references):
    selected = set(ids.tolist())
    hits = total = 0
    for workload, tokens in references.items():
        matched = sum(token in selected for token in tokens)
        hits += matched
        total += len(tokens)
        print(f"{workload} {matched}/{len(tokens)} ({100 * matched / len(tokens):.6f}%)")
    print(f"total {hits}/{total} ({100 * hits / total:.6f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--size", type=int, default=32768)
    parser.add_argument("--calibration", type=Path, help="JSON mapping calibration workloads to output token IDs.")
    parser.add_argument("--references", type=Path, help="JSON mapping workloads to output token IDs.")
    args = parser.parse_args()
    tokenizer = json.loads((args.tokenizer / "tokenizer.json").read_text(encoding="utf-8"))
    frequencies = Counter()
    if args.calibration is not None:
        calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
        frequencies.update(token for tokens in calibration.values() for token in tokens)
    ids = shortlist(tokenizer, args.size, frequencies)
    if ids.numel() != args.size or ids.min() < 0 or ids.max() >= VOCAB_SIZE or ids.unique().numel() != args.size:
        raise ValueError("Draft vocabulary must contain the requested number of unique, valid token IDs.")
    with TemporaryDirectory(dir=args.output.parent) as directory:
        output = Path(directory) / "draft_vocab.pt"
        torch.save(ids, output)
        verified = torch.load(output, map_location="cpu", weights_only=True)
        if not torch.equal(verified, ids):
            raise ValueError("Draft vocabulary failed its serialization round trip.")
        output.replace(args.output)
    print(f"{args.output} ({ids.numel()} unique INT32 IDs, min={ids.min().item()}, max={ids.max().item()})")
    if args.references is not None:
        coverage(ids, json.loads(args.references.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
