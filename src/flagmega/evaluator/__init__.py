# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluator namespace."""

from flagmega.evaluator.context import EvaluationContext, EvaluationFrame
from flagmega.evaluator.cost import CostCoverage, CostCoverageEntry, inspect_cost_coverage
from flagmega.evaluator.result import EvaluationResult
from flagmega.evaluator.support import (
    EvaluationHandlerGap,
    EvaluationSupport,
    inspect_evaluation_support,
)
from flagmega.evaluator.torch_backend import (
    CheckpointWeightResolver,
    DictWeightResolver,
    TorchEvaluator,
    iter_materialized_constant_assets,
    materialize_constant_recipe,
    materialize_constant_assets,
)
from flagmega.evaluator.numpy_backend import (
    NumpyMaterializationContext,
    iter_numpy_materialized_constant_assets,
)
from flagmega.ir.ops.math._block_scaled import block_scaled_linear, dynamic_block_quant_dequant
from flagmega.abi.states.gdn import GatedDeltaNetState, create_gdn_state
from flagmega.ir.state_schemas.gdn import (
    GatedDeltaNetStateConfig,
    GatedDeltaNetStateDimKind,
    GatedDeltaNetStateKind,
    gdn_state_config,
)
from flagmega.abi.states.kda import KdaState, create_kda_state
from flagmega.ir.state_schemas.kda import KdaStateConfig
from flagmega.abi.states.paged_attention import PagedAttentionState, create_paged_attention_state
from flagmega.ir.state_schemas.paged_attention import PagedAttentionStateConfig
from flagmega.ir.ops.nn.embedding.token_embedding import embedding
from flagmega.ir.ops.nn.recurrent.gated_delta_net import gated_delta_net
from flagmega.evaluator.providers.recurrent_providers import gated_delta_net_convolution
from flagmega.ir.ops.nn.recurrent.gdn_recurrent_core import gated_delta_net_recurrent_core
from flagmega.ir.ops.nn.norm.rms_norm import rms_norm
from flagmega.evaluator.providers.attention_providers import qwen3_paged_attention

from flagmega.evaluator.providers import default_evaluate_registry
from flagmega.ir.ops.core import set_evaluate_dispatcher

set_evaluate_dispatcher(default_evaluate_registry)

__all__ = [
    "CheckpointWeightResolver",
    "CostCoverage",
    "CostCoverageEntry",
    "DictWeightResolver",
    "EvaluationContext",
    "EvaluationFrame",
    "EvaluationHandlerGap",
    "EvaluationResult",
    "EvaluationSupport",
    "GatedDeltaNetState",
    "GatedDeltaNetStateConfig",
    "GatedDeltaNetStateDimKind",
    "GatedDeltaNetStateKind",
    "KdaState",
    "KdaStateConfig",
    "PagedAttentionState",
    "PagedAttentionStateConfig",
    "TorchEvaluator",
    "NumpyMaterializationContext",
    "block_scaled_linear",
    "create_gdn_state",
    "create_kda_state",
    "create_paged_attention_state",
    "dynamic_block_quant_dequant",
    "embedding",
    "gated_delta_net",
    "gated_delta_net_convolution",
    "gated_delta_net_recurrent_core",
    "gdn_state_config",
    "inspect_evaluation_support",
    "inspect_cost_coverage",
    "iter_materialized_constant_assets",
    "iter_numpy_materialized_constant_assets",
    "materialize_constant_recipe",
    "materialize_constant_assets",
    "rms_norm",
    "qwen3_paged_attention",
]
