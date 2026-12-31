# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed expert cache header shared by launch code and storage management."""

MAX_SLOTS = 256
REFERENCE_WORDS = MAX_SLOTS // 64
SLOT_COUNT, FIRST_SLOT, HAND, HITS, MISSES, COPY_MASK, REFERENCES = range(7)
CACHE_HEADER = REFERENCES + REFERENCE_WORDS
