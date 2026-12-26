# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared coordinate and vocabulary sizes for the draft model."""

from flagmega.ir.schemas.states.speculative_verify import MAX_SPECULATIVE_TAP_WINDOW

HIDDEN = 2048
TAP_LAYERS = (19, 23, 27, 31, 35)
CAPACITY = 2112
WINDOW = MAX_SPECULATIVE_TAP_WINDOW
_COMMIT_CHUNK = 256
BASE_ROWS = 24000
CONTEXT_ROWS = 1024
HEAD_ROWS = 25088
VOCAB_SIZE = 248320
MASK_ID = 248077
