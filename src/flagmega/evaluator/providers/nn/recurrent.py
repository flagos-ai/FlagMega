# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for recurrent operators."""

from __future__ import annotations

from flagmega.evaluator.providers.nn.delta_rule import delta_rule_log_prefix as delta_rule_log_prefix
from flagmega.evaluator.providers.nn.delta_rule import (
    evaluate_delta_rule_block_update as evaluate_delta_rule_block_update,
)
from flagmega.evaluator.providers.nn.delta_rule import (
    evaluate_delta_rule_chunk_fixup as evaluate_delta_rule_chunk_fixup,
)
from flagmega.evaluator.providers.nn.delta_rule import (
    evaluate_delta_rule_chunk_transfer as evaluate_delta_rule_chunk_transfer,
)
from flagmega.evaluator.providers.nn.delta_rule import (
    evaluate_delta_rule_chunked_block_update as evaluate_delta_rule_chunked_block_update,
)
from flagmega.evaluator.providers.nn.delta_rule import (
    evaluate_delta_rule_coefficients as evaluate_delta_rule_coefficients,
)
from flagmega.evaluator.providers.nn.delta_rule import evaluate_delta_rule_gates as evaluate_delta_rule_gates
from flagmega.evaluator.providers.nn.delta_rule import evaluate_delta_rule_log_prefix as evaluate_delta_rule_log_prefix
from flagmega.evaluator.providers.nn.delta_rule import evaluate_gated_delta_net as evaluate_gated_delta_net
from flagmega.evaluator.providers.nn.delta_rule import evaluate_gdn_convolution as evaluate_gdn_convolution
from flagmega.evaluator.providers.nn.delta_rule import evaluate_gdn_fused_q8 as evaluate_gdn_fused_q8
from flagmega.evaluator.providers.nn.delta_rule import evaluate_gdn_recurrent_core as evaluate_gdn_recurrent_core
from flagmega.evaluator.providers.nn.delta_rule import evaluate_gdn_state_slice as evaluate_gdn_state_slice
from flagmega.evaluator.providers.nn.delta_rule import gated_delta_net_convolution as gated_delta_net_convolution
from flagmega.evaluator.providers.nn.gated_delta_core import (
    gated_delta_net_recurrent_core as gated_delta_net_recurrent_core,
)
from flagmega.evaluator.providers.nn.kda import evaluate_kda_convolution as evaluate_kda_convolution
from flagmega.evaluator.providers.nn.kda import evaluate_kda_gated_recurrent_core as evaluate_kda_gated_recurrent_core
from flagmega.evaluator.providers.nn.kda import evaluate_kda_gated_step as evaluate_kda_gated_step
from flagmega.evaluator.providers.nn.kda import evaluate_kda_input_projection as evaluate_kda_input_projection
from flagmega.evaluator.providers.nn.kda import evaluate_kda_recurrent_core as evaluate_kda_recurrent_core
from flagmega.evaluator.providers.nn.ple import evaluate_ple_convolution as evaluate_ple_convolution
from flagmega.evaluator.providers.nn.ple import evaluate_ple_gate as evaluate_ple_gate
from flagmega.evaluator.providers.nn.ple import evaluate_ple_gated_norm as evaluate_ple_gated_norm
from flagmega.evaluator.providers.nn.ple import evaluate_ple_gated_short_conv as evaluate_ple_gated_short_conv
from flagmega.evaluator.providers.nn.ple import evaluate_ple_grouped_gate as evaluate_ple_grouped_gate
from flagmega.evaluator.providers.nn.ple import evaluate_ple_short_conv as evaluate_ple_short_conv
from flagmega.evaluator.providers.nn.ple import evaluate_ple_state_slice as evaluate_ple_state_slice
from flagmega.evaluator.providers.nn.ple import ple_convolution as ple_convolution

HANDLERS = {
    "nn.delta_rule_block_update": evaluate_delta_rule_block_update,
    "nn.delta_rule_chunk_transfer": evaluate_delta_rule_chunk_transfer,
    "nn.delta_rule_chunk_fixup": evaluate_delta_rule_chunk_fixup,
    "nn.delta_rule_chunked_block_update": evaluate_delta_rule_chunked_block_update,
    "nn.delta_rule_coefficients": evaluate_delta_rule_coefficients,
    "nn.gated_delta_net": evaluate_gated_delta_net,
    "nn.kda_convolution": evaluate_kda_convolution,
    "nn.kda_recurrent_core": evaluate_kda_recurrent_core,
    "nn.kda_gated_recurrent_core": evaluate_kda_gated_recurrent_core,
    "nn.kda_gated_step": evaluate_kda_gated_step,
    "nn.kda_input_projection": evaluate_kda_input_projection,
    "nn.ple_gate": evaluate_ple_gate,
    "nn.ple_short_conv": evaluate_ple_short_conv,
    "nn.ple_grouped_gate": evaluate_ple_grouped_gate,
    "nn.ple_gated_norm": evaluate_ple_gated_norm,
    "nn.ple_convolution": evaluate_ple_convolution,
    "nn.ple_state_slice": evaluate_ple_state_slice,
    "nn.ple_gated_short_conv": evaluate_ple_gated_short_conv,
    "nn.delta_rule_gates": evaluate_delta_rule_gates,
    "nn.delta_rule_log_prefix": evaluate_delta_rule_log_prefix,
    "nn.gdn_convolution": evaluate_gdn_convolution,
    "nn.gdn_fused_q8": evaluate_gdn_fused_q8,
    "nn.gdn_recurrent_core": evaluate_gdn_recurrent_core,
    "nn.gdn_state_slice": evaluate_gdn_state_slice,
}
