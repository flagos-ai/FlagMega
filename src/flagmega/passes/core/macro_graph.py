# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""High-level graph, layout and distribution passes."""

from dataclasses import replace

from flagmega.ir.schemas.constant_recipe import ConstantPhase
from flagmega.passes.core.constants import (
    ConstantCSEPass,
    constant_phase,
    freeze_constant_islands,
    thaw_constant_islands,
)
from flagmega.passes.core.g3_adapter_inventory import check_g3_adapters
from flagmega.passes.core.shape_bucket import bind_shape_buckets
from flagmega.passes.core.target_independent import decompose_complex_ops
from flagmega.passes.distributed.pass_driver import AutoDistributedPass
from flagmega.passes.distributed.search.independent_task_domain import (
    apply_independent_task_domains,
    prepare_ordinary_decode,
)
from flagmega.passes.functions import (
    hoist_call_invariant_expressions,
    post_function_boundary_pack_propagation,
    propagate_function_boundary_layouts,
    remove_unused_functions,
    thread_norm_stats_across_function_boundaries,
)
from flagmega.passes.functions.form_function_add_norm_stats import form_add_norm_stats
from flagmega.passes.functions.pack_entry_parameter_views import view_entry_parameter_packs
from flagmega.passes.graph.moe.form_dense_routing import form_dense_routing
from flagmega.passes.graph.recurrent.form_parallel_ple import form_parallel_ple, mark_parallel_ple_domains
from flagmega.passes.graph.residual.form_hyper_inject import hoist_gated_projection_gates
from flagmega.passes.vectorize.auto_vectorize import AutoVectorizePass
from flagmega.rules import DataflowRewriter
from flagmega.rules.neutral import auto_packing_neutral_rules

PENDING = "pending_macro_selection"


def mark_pending(module, phase):
    return replace(module, metadata={**module.metadata, PENDING: phase})


def clear_pending(module):
    return replace(module, metadata={key: value for key, value in module.metadata.items() if key != PENDING})


def canonicalize(module, _target, _hooks):
    return ConstantCSEPass().run(remove_unused_functions(module))


def refine_buckets(module, target, _hooks):
    if getattr(target, "supports_symbolic_checkpoints", False) and "shape_bucket" not in module.metadata:
        return module
    return bind_shape_buckets(module)


def rewrite_graph(module, target, hooks):
    disabled = target.hardware.disabled_graph_rewrites
    module = decompose_complex_ops(
        module,
        interleaved_projection="interleaved_projection" not in disabled,
        rms_norm_rope="rms_norm_rope" not in disabled,
    )
    prefill = getattr(target, "symbolic_prefill", False)
    module = form_dense_routing(module, prefill_router=prefill)
    if "parallel_ple" not in disabled:
        module = mark_parallel_ple_domains(form_parallel_ple(module, prefill=prefill))
    module = hooks.run("post_decompose", module)
    return hoist_call_invariant_expressions(hooks.run("prepare_before_hoist", module))


def propose_vectorization(module, target, hooks):
    module = hooks.run("prepare_pre_vectorize", module)
    module = hooks.run("pre_vectorization", prepare_ordinary_decode(module, target))
    return AutoVectorizePass.propose(module, target)


def apply_vectorization(module, target):
    return hoist_gated_projection_gates(AutoVectorizePass.run(module, target))


def plan_layout(module, target, hooks, *, pause=False):
    pending = module.metadata.get(PENDING)
    packing = hooks.require("packing_policy")
    if pending is None:
        module = propose_vectorization(module, target, hooks)
        if pause and any(point.kind == "vectorization" for point in module.selection_points):
            return mark_pending(module, "vectorization")
    if pending != "packing":
        module = clear_pending(module)
        module = apply_vectorization(module, target)
        module = packing.propose(module, target)
        if pause and any(point.kind == "packing" for point in module.selection_points):
            return mark_pending(module, "packing")
    module = packing.apply(clear_pending(module), target)
    return DataflowRewriter(auto_packing_neutral_rules()).rewrite(module)


def finish_boundary_layouts(module, target, hooks):
    module = propagate_function_boundary_layouts(module)
    module = post_function_boundary_pack_propagation(module, target)
    module = thread_norm_stats_across_function_boundaries(module)
    module = hooks.run("post_auto_packing", module)
    if getattr(target, "combines_add_norm_stats", True):
        module = form_add_norm_stats(module)
    module = remove_unused_functions(module)
    return view_entry_parameter_packs(module) if getattr(target, "entry_parameter_pack_views", False) else module


def freeze_for_distribution(module, hooks):
    if constant_phase(module) == ConstantPhase.FROZEN:
        return module
    module = hooks.run("prepare_pre_vectorize", remove_unused_functions(module))
    return freeze_constant_islands(module)


def prepare_distribution(module, target, hooks=None):
    if hooks is None:
        from flagmega.passes.core.pipeline import TargetHooks

        hooks = TargetHooks(target)
    module = hooks.run("prepare_distribution_domains", module)
    module = freeze_for_distribution(module, hooks)
    return hooks.run("prepare_distribution_search", apply_independent_task_domains(module, target))


def distribute(module, target, hooks, *, pause=False, locked_constant_chip_sbps=None, require_adapter_free=False):
    options = {"locked_constant_chip_sbps": locked_constant_chip_sbps}
    if module.metadata.get(PENDING) == "distribution":
        result = AutoDistributedPass.apply(clear_pending(module), target, **options)
    else:
        module = finish_boundary_layouts(module, target, hooks)
        if require_adapter_free:
            check_g3_adapters(module, checkpoint="02_AutoPackingPass/After")
        module = prepare_distribution(freeze_for_distribution(module, hooks), target, hooks)
        if pause:
            return mark_pending(AutoDistributedPass.propose(module, target, **options), "distribution")
        result = AutoDistributedPass.run(module, target, **options)
    # Keep the materialized chip sharding visible at this boundary. The next
    # stage reopens the frozen recipes before rewriting distributed values.
    return result


def thaw_distribution(module):
    return thaw_constant_islands(module) if constant_phase(module) == ConstantPhase.FROZEN else module
