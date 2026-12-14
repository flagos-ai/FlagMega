# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed opt-ins to experimental ordinary native packed dot candidates."""
from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import verify_module

POLICY = 'packed-linear-row-tile/v1'
Q5K_HEADER_WORDS_POLICY = 'packed-q5k-header-words/v1'
ROUTED_Q4K_HEADER_WORDS_POLICY = 'packed-routed-q4k-header-words/v1'
ROUTED_IQ4XS_HEADER_POLICY = 'packed-routed-iq4xs-header-words/v1'
Q8_SCALE_BLOCKS_POLICY = 'packed-q8-scale-blocks/v1'
Q6_TAIL_SCALE_POLICY = 'packed-q6-tail-scale/v1'


def plan_packed_q6_tail_scale(module):
    if module.stage != 'imported':
        raise IRVerificationError('Q6_K tail scales must be selected from imported SSA')
    return verify_module(replace(module, metadata={**module.metadata, 'packed_q6_tail_scale_policy': Q6_TAIL_SCALE_POLICY}))


def plan_packed_q8_scale_blocks(module, *, two_rows=False):
    if module.stage != 'imported':
        raise IRVerificationError('Q8_0 block scales must be selected from imported SSA')
    metadata = {**module.metadata, 'packed_q8_scale_policy': Q8_SCALE_BLOCKS_POLICY}
    if two_rows:
        metadata['packed_q8_two_rows'] = True
    return verify_module(replace(module, metadata=metadata))


def plan_routed_iq4xs_header_words(module):
    if module.stage != 'imported':
        raise IRVerificationError('Routed IQ4_XS header words must start from imported SSA')
    return verify_module(replace(module, metadata={**module.metadata,
                                                   'packed_iq4xs_header_policy': ROUTED_IQ4XS_HEADER_POLICY}))


def plan_routed_q4k_header_words(module):
    if module.stage != 'imported':
        raise IRVerificationError('Routed Q4_K header words must start from imported SSA')
    return verify_module(replace(module, metadata={**module.metadata,
                                                   'packed_routed_header_policy': ROUTED_Q4K_HEADER_WORDS_POLICY}))


def plan_packed_q5k_header_words(module):
    if module.stage != 'imported':
        raise IRVerificationError('Packed Q5_K header words must start from imported SSA')
    return verify_module(replace(module, metadata={**module.metadata, 'packed_header_policy': Q5K_HEADER_WORDS_POLICY}))


def plan_packed_linear_tiles(module):
    if module.stage != 'imported':
        raise IRVerificationError('Packed linear row selection must start from imported SSA')
    # The policy is replayable; post-distribution candidate selection re-proves
    # all types/effects and codegen independently verifies physical bindings.
    return verify_module(replace(module, metadata={**module.metadata, 'packed_linear_tile_policy': POLICY}))


def plan_packed_q6_halfwords(module):
    return verify_module(replace(module, metadata={**module.metadata, 'packed_q6_halfwords': True}))
