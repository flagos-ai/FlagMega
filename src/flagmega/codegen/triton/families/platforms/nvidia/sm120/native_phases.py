# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 program entry points and isolation contracts."""

CONVOLUTION = "sm120_conv_l2"
RECURRENT = "sm120_v4_split"
VARIANTS = (CONVOLUTION, RECURRENT)


ENTRY_SYMBOLS = {
    ("dual_rms_norm_q8", "sm120_fused"): "flagmega_dual_rms_norm_q8_sm120",
    ("add_rms_norm_q8", "sm120_fused"): "flagmega_main_program_9_add_rms_norm_q8",
    ("norm_apply_q8", "sm120_fused"): "flagmega_main_program_1_norm_apply_q8",
    ("add_norm_stats", "sm120_fast"): "flagmega_main_program_15_add_norm_stats_fast",
    ("norm_stats", "sm120_fast"): "flagmega_norm_stats_sm120_fast",
    ("norm_apply", "sm120_fast"): "flagmega_norm_apply_sm120_fast",
}


def native_norm_entry(parameters):
    return ENTRY_SYMBOLS.get((parameters.get("family"), parameters.get("variant")))


def uses_native_phase(parameters):
    return parameters.get("variant") in VARIANTS or native_norm_entry(parameters) is not None
