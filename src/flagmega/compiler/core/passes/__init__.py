# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega pass management namespace."""

from flagmega.compiler.core.passes.core.analysis import AnalysisCacheKey, AnalysisManager, AnalysisProvider
from flagmega.compiler.core.passes.core.constants import (
    ConstantCSEPass,
    ConstnessAnalysis,
    ConstnessResult,
    FreezeConstantIslandsPass,
    constant_phase,
    freeze_constant_islands,
    require_constants_open,
)
from flagmega.compiler.core.passes.core.context import RunPassContext, current_pass_context
from flagmega.compiler.core.passes.core.function_pass import (
    FunctionalFunctionPass,
    FunctionPass,
    FunctionTraversalOrder,
)
from flagmega.compiler.core.passes.core.manager import (
    FunctionalPass,
    ModulePass,
    PassExecution,
    PassManager,
    PassResult,
)
from flagmega.compiler.core.passes.core.prim_function_pass import (
    FunctionalPrimFunctionPass,
    PrimFuncPass,
    PrimFunctionPass,
)
from flagmega.compiler.core.passes.core.rewriter import (
    DataflowPass,
    EGraphConstructPass,
    EGraphExtractPass,
    EGraphRulesPass,
)
from flagmega.compiler.core.passes.core.shape_bucket import (
    DECLARATION_SCHEMA_V2,
    REFINEMENT_SCHEMA,
    ShapeBucketSpec,
    bind_shape_buckets,
    bucket_cost_bindings,
    bucket_index_for,
    compute_segment_list,
    parse_shape_bucket,
    refine_shape_bucket,
    shape_bucket_bindings,
    shape_bucket_declaration,
    shape_bucket_segments,
    shape_bucket_specs,
)
from flagmega.compiler.core.passes.distributed import AutoDistributedPass
from flagmega.compiler.core.passes.vectorize.auto_vectorize import AutoVectorizePass

__all__ = [
    "AutoVectorizePass",
    "AutoDistributedPass",
    "fold_materialized_packed_qkv_parallel_linear_combine",
    "lower_packed_qkv_parallel_linear_combine",
    "AnalysisCacheKey",
    "AnalysisManager",
    "AnalysisProvider",
    "ConstantCSEPass",
    "ConstnessAnalysis",
    "ConstnessResult",
    "FreezeConstantIslandsPass",
    "FunctionalPass",
    "FunctionalFunctionPass",
    "FunctionalPrimFunctionPass",
    "FunctionPass",
    "FunctionTraversalOrder",
    "PrimFuncPass",
    "PrimFunctionPass",
    "DataflowPass",
    "EGraphConstructPass",
    "EGraphExtractPass",
    "EGraphRulesPass",
    "ModulePass",
    "PassExecution",
    "PassManager",
    "PassResult",
    "RunPassContext",
    "constant_phase",
    "freeze_constant_islands",
    "require_constants_open",
    "current_pass_context",
    "DECLARATION_SCHEMA_V2",
    "REFINEMENT_SCHEMA",
    "ShapeBucketSpec",
    "bind_shape_buckets",
    "bucket_cost_bindings",
    "bucket_index_for",
    "compute_segment_list",
    "parse_shape_bucket",
    "refine_shape_bucket",
    "shape_bucket_bindings",
    "shape_bucket_declaration",
    "shape_bucket_segments",
    "shape_bucket_specs",
]
