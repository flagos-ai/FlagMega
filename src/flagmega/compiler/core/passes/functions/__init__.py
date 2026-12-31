# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Function-boundary transformations shared by middle-end stages."""


from flagmega.compiler.core.passes.functions.analysis.graph import (
    callee_first_functions,
    function_nodes,
    reusable_function_node_ids,
    static_function_invocation_counts,
    static_node_invocation_counts,
)
from flagmega.compiler.core.passes.functions.eliminate_unused_functions import remove_unused_functions
from flagmega.compiler.core.passes.functions.propagate_distributed_boundary_layout import (
    propagate_post_auto_distributed_function_boundary_layouts,
)

from .hoist_call_invariants import hoist_call_invariant_expressions
from .lift_constant_expressions import lift_constant_parameter_expressions
from .outline_stages import FunctionStage, outline_function_stages

__all__ = [
    'FunctionStage',
    'outline_function_stages',
    'callee_first_functions',
    'function_nodes',
    'remove_unused_functions',
    'propagate_post_auto_distributed_function_boundary_layouts',
    'reusable_function_node_ids',
    'static_function_invocation_counts',
    'static_node_invocation_counts',
    'lift_constant_parameter_expressions',
    'hoist_call_invariant_expressions',
]
