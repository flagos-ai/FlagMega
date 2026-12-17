# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Legality analysis for RMSNorm apply into consumer-local staging."""

from flagmega.ir.norm_consumer import (
    NormConsumerMatch as NormConsumerMatch,
    find_norm_consumer_matches as find_norm_consumer_matches,
    _rms_contract as _rms_contract,
    _constant_splat_value as _constant_splat_value,
)
