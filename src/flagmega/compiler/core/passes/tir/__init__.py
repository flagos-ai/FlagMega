# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""TIR graph analyses and transformations."""


from flagmega.compiler.core.passes.tir.analysis.norm_consumer import NormConsumerMatch, find_norm_consumer_matches
from flagmega.compiler.core.passes.tir.analysis.projection_logits_argmax import (
    ProjectionLogitsArgmaxMatch,
    find_projection_logits_argmax_matches,
)
from flagmega.compiler.core.passes.tir.analysis.projection_residual_norm import (
    ProjectionResidualNormMatch,
    find_projection_residual_norm_matches,
)
from flagmega.compiler.core.passes.tir.lowering.bind_prim_function_buffers import (
    BindPrimFunctionBuffersPass,
    bind_prim_function_buffers,
)
from flagmega.compiler.core.passes.tir.lowering.lower_transfer_pipeline_regions import lower_transfer_pipeline_regions
from flagmega.compiler.core.passes.tir.lowering.lower_tuple_boxing import lower_tuple_boxing
from flagmega.compiler.core.passes.tir.lowering.materialize_execution_functions import materialize_execution_functions
from flagmega.compiler.core.passes.tir.lowering.materialize_kernel_definitions import (
    MaterializeKernelDefinitionsPass,
    materialize_kernel_definitions,
)
from flagmega.compiler.core.passes.tir.lowering.materialize_kernel_functions import (
    MaterializeKernelPrimFunctionsPass,
)
from flagmega.compiler.core.passes.tir.lowering.materialize_memory_synchronization import (
    materialize_memory_synchronization,
    memory_synchronization_from_execution_functions,
)
from flagmega.compiler.core.passes.tir.lowering.plan_function_memory import (
    FUNCTION_MEMORY_PLACEMENT_SCHEMA,
    MEMORY_SPACE_METADATA,
    plan_function_memory,
)
from flagmega.compiler.core.passes.tir.lowering.specialize_prim_function_layouts import (
    specialize_prim_functions_for_buffer_layouts,
)

__all__ = [
    "NormConsumerMatch",
    "find_norm_consumer_matches",
    "ProjectionLogitsArgmaxMatch",
    "find_projection_logits_argmax_matches",
    "ProjectionResidualNormMatch",
    "find_projection_residual_norm_matches",
    "BindPrimFunctionBuffersPass",
    "bind_prim_function_buffers",
    "lower_transfer_pipeline_regions",
    "lower_tuple_boxing",
    "materialize_execution_functions",
    "MaterializeKernelDefinitionsPass",
    "materialize_kernel_definitions",
    "MaterializeKernelPrimFunctionsPass",
    "materialize_memory_synchronization",
    "memory_synchronization_from_execution_functions",
    "FUNCTION_MEMORY_PLACEMENT_SCHEMA",
    "MEMORY_SPACE_METADATA",
    "plan_function_memory",
    "specialize_prim_functions_for_buffer_layouts",
 ]
