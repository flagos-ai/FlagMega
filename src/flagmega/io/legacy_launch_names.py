# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Wire identifiers for validating execution packages emitted by existing targets."""

VECTOR_CORE_PLATFORM = "ascend"
DSP_PLATFORM = "hexagon"
LEGACY_PREFILL_ARCH = "sm120"

VECTOR_CORE_PARAMETER_PREFIX = "ascend_"
VECTOR_CORE_STAGE_COUNT = "ascend_num_stages"
PERSISTENT_VECTOR_CORE = "persistent_ascend"
VECTOR_CORE_COMPILE_OPTIONS = "ascend_npu_options"

DSP_NATIVE_LAUNCH_FIELDS = ("hexagon_execution_plan", "hexagon_launch_flags")
WHOLE_HEAD_VARIANTS = frozenset({
    "whole_head_sm90_core_v4", "whole_head_sm90_norm_v4", "whole_head_sm90_prep_v4",
    "whole_head_sm90_core_v5", "whole_head_sm90_norm_v5", "whole_head_sm90_prep_v5",
    "whole_head_sm90_state_load_v5",
})

CHUNKED_WY = "sm120_chunked_wy"
TOKEN_SCAN = "sm120_token_scan"
PAGED_FLASH = "sm120_paged_flash"
PREPARED_PREFILL = "sm120_prefill"
PHASED_MMA = "sm120_mma"
PREFILL_EXPERT_NORM_FUSED = "sm120_prefill_expert_norm_fused"
MLP_DOWN = "sm120_mlp_down_v1"
MLP_DOWN_MULTIROW = "sm120_mlp_down_m6_v1"
MLP_PREPARE = "sm120_q8_prepare_v1"
MLP_PREPARE_MULTIROW = "sm120_q8_prepare_m6_v1"
