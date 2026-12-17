# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Operator registration for this dialect."""

from flagmega.dialects.quantized_hw.ops import add_rms_norm_q8_prepare as add_rms_norm_q8_prepare
from flagmega.dialects.quantized_hw.ops import dual_rms_norm_q8_prepare as dual_rms_norm_q8_prepare
from flagmega.dialects.quantized_hw.ops import gdn_fused_q8 as gdn_fused_q8
from flagmega.dialects.quantized_hw.ops import iq4_q8_common as iq4_q8_common
from flagmega.dialects.quantized_hw.ops import iq4_xs_q8_1_glu as iq4_xs_q8_1_glu
from flagmega.dialects.quantized_hw.ops import iq4_xs_q8_1_interleaved_projection as iq4_xs_q8_1_interleaved_projection
from flagmega.dialects.quantized_hw.ops import iq4_xs_q8_1_matmul as iq4_xs_q8_1_matmul
from flagmega.dialects.quantized_hw.ops import norm_apply_q8_prepare as norm_apply_q8_prepare
from flagmega.dialects.quantized_hw.ops import nvfp4 as nvfp4
from flagmega.dialects.quantized_hw.ops import nvfp4_packing as nvfp4_packing
from flagmega.dialects.quantized_hw.ops import q6_k_q8_1_prepare as q6_k_q8_1_prepare
from flagmega.dialects.quantized_hw.ops import q8_1_prepare as q8_1_prepare
from flagmega.ir.verify import register_retired_metadata_key

register_retired_metadata_key("r004_native_model_request")
