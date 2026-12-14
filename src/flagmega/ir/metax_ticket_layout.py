# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Word ranges for the serialized C550 last-arriver ticket bank.

A completed power-of-two arrival epoch returns its low bits to zero even on
int32 wrap. Replays may reuse tickets, but must not overlap on this bank, and
reset must not clear it. After an incomplete epoch reconstruct the runtime.
"""

from flagmega.errors import CodegenError

BANK_WORDS = 256
HC_UP = range(0, 8)
MOE_ROUTER = range(8, 9)
MOE_SHARED = range(16, 32)
GDN_HEAD = range(32, 64)
GDN_CONV = range(64, 96)
MOE_EXPERT = range(128, 176)
NEXTN_SWIGLU = range(180, 188)
HEAD_FINALIZE = range(240, 243)
HEAD_PARTICIPANTS = 832
HEAD_EPOCH = 1024
HEAD_EXTRA_CREDITS = HEAD_EPOCH - HEAD_PARTICIPANTS


def validate_layout():
    regions = (HC_UP, MOE_ROUTER, MOE_SHARED, GDN_HEAD, GDN_CONV,
               MOE_EXPERT, NEXTN_SWIGLU, HEAD_FINALIZE)
    end = 0
    for region in regions:
        if not end <= region.start < region.stop <= BANK_WORDS:
            raise CodegenError('C550 ticket regions overlap or exceed the bank.')
        end = region.stop


def bounds(region):
    return [region.start, region.stop]
