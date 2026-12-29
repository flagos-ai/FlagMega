# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a test compiler using an explicitly supplied target policy."""

from dataclasses import replace

from flagmega import CompileOptions, Compiler
from flagmega.hosting import CompilerHost
from flagmega.compiler.targets import NvidiaSm90Target


def compiler_for_target(target, options=None):
    options = replace(options or CompileOptions(), target=target.name)
    host = CompilerHost.create_default()
    host.targets.pop(target.name, None)

    def factory(context):
        configure = getattr(target, "for_profile", None)
        if configure is not None and context.module_profile is not None:
            return configure(context.module_profile)
        return target

    host.register_target(target.name, factory)
    return Compiler(options, host=host)


def packing_candidates(compiler, module):
    """Expose packing after the layout stage applies the selected vector lanes."""
    from flagmega.compiler.core.passes.core.macro_graph import PENDING

    proposal = compiler.compile(module, stop_after="plan-layout").module
    if proposal.metadata.get(PENDING) == "vectorization":
        proposal = compiler.run_stage(proposal, "plan-layout").module
    return proposal


def vectorized_graph(compiler, module):
    """Exercise the vectorization pass before weight packing rewrites the graph."""
    from flagmega.compiler.core.passes.core.macro_graph import PENDING, apply_vectorization, clear_pending

    proposal = compiler.compile(module, stop_after="plan-layout").module
    if proposal.metadata.get(PENDING) == "vectorization":
        return apply_vectorization(clear_pending(proposal), compiler.target)
    return proposal


def memory_placed_tir(compiler, module):
    scheduled = compiler.compile(module, stop_after="schedule-kernels", expose_candidates=False).module
    return compiler.target.bufferization_policy.plan_function_memory(scheduled)


def align_tir(compiler, module):
    from flagmega.compiler.core.passes.core.macro_lowering import align_storage

    lowered = compiler.compile(module, stop_after="lower-tir").module
    return align_storage(lowered, compiler.target, compiler.target.microkernel_selection_policy)


def layout_before_distribution(compiler, module, *, freeze=False):
    from flagmega.compiler.core.passes.core.macro_graph import finish_boundary_layouts, prepare_distribution
    from flagmega.compiler.core.passes.core.pipeline import TargetHooks

    packed = compiler.compile(module, stop_after="plan-layout", expose_candidates=False).module
    hooks = TargetHooks(compiler.target)
    result = finish_boundary_layouts(packed, compiler.target, hooks)
    return prepare_distribution(result, compiler.target, hooks) if freeze else result


class ScalarSm90Target(NvidiaSm90Target):
    """Use scalar storage in tests that isolate program partitioning."""

    def prefer_scalar_vectorization(self, node, module):
        return True
