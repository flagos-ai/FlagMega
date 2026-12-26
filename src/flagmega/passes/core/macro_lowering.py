# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fusion, semantic lowering, kernel scheduling and buffer planning."""

from dataclasses import replace

from flagmega.abi.package.package_plan import selected_kernel_nodes
from flagmega.passes.core.constants import ConstantCSEPass, FreezeConstantIslandsPass
from flagmega.passes.core.g3_adapter_inventory import check_g3_adapters
from flagmega.passes.core.macro_graph import PENDING, clear_pending, mark_pending, thaw_distribution
from flagmega.passes.core.rewriter import DataflowPass
from flagmega.passes.distributed.policy import lower_vectorization_contracts
from flagmega.passes.functions import (
    lift_constant_parameter_expressions,
    propagate_post_auto_distributed_function_boundary_layouts,
    sink_norm_stats_boxing_across_function_boundaries,
)
from flagmega.passes.graph.matmul.combine_packed_qkv import (
    fold_materialized_packed_qkv_parallel_linear_combine,
    lower_packed_qkv_parallel_linear_combine,
)
from flagmega.passes.graph.norm.form_norm_stats import (
    finalize_norm_stats_bindings,
    fuse_norm_stats_apply,
    lower_add_norm_stats,
)
from flagmega.passes.graph.residual.form_hyper_inject import hoist_gated_projection_gates
from flagmega.passes.graph.tensor.fuse_regions import fuse_regions as form_regions
from flagmega.passes.tir.fusion.fuse_attention_gate import fuse_attention_gate
from flagmega.passes.tir.fusion.fuse_bank_qkv_weights import fuse_bank_qkv_weights
from flagmega.passes.tir.fusion.fuse_distributed_ops import fuse_distributed_ops
from flagmega.passes.tir.lowering.canonicalize_weights import canonicalize_packed_qkv_weights
from flagmega.passes.tir.lowering.lower_tensor_subspans import lower_tensor_subspans
from flagmega.passes.tir.lowering.lower_transfer_pipeline_regions import lower_transfer_pipeline_regions
from flagmega.passes.tir.lowering.lower_tuple_boxing import lower_tuple_boxing
from flagmega.passes.tir.lowering.materialize_execution_functions import materialize_execution_functions
from flagmega.passes.tir.lowering.plan_storage_alignments import plan_storage_alignments


def finalize_distributed_layouts(module, target):
    module = thaw_distribution(module)
    module = fold_materialized_packed_qkv_parallel_linear_combine(module)
    module = lower_packed_qkv_parallel_linear_combine(module)
    module = sink_norm_stats_boxing_across_function_boundaries(module)
    module = propagate_post_auto_distributed_function_boundary_layouts(
        module, target.distributed_reshard_realization_policy(),
    )
    module = finalize_norm_stats_bindings(module)
    module = sink_norm_stats_boxing_across_function_boundaries(module)
    return lower_vectorization_contracts(lower_add_norm_stats(module))


def fuse_regions(module, target, hooks, *, preserve_sharded_views=False, require_adapter_free=False):
    module = finalize_distributed_layouts(module, target)
    rules = hooks.get("fusion_rules", tuple)()
    module = DataflowPass(
        "AbsorbSupportedNumericBoundariesAfterDistribution", rules, rewrite_constants=False,
    ).run(fuse_attention_gate(module))
    if require_adapter_free:
        check_g3_adapters(module, checkpoint="03_AutoDistributedPass/After")
    module = fuse_norm_stats_apply(module)
    module = ConstantCSEPass().run(hooks.run("prepare_constant_cse", module))
    module = lift_constant_parameter_expressions(module)
    module = FreezeConstantIslandsPass().run(module, preserve_sharded_views=preserve_sharded_views)
    fuse = hooks.get("fuse_distributed_ops")
    module = (fuse(module) if fuse else
              fuse_distributed_ops(module, fusion_rules=rules, fuse_qkv_cache_front=False))
    policy = hooks.get("region_fusion_policy")
    if policy is not None:
        module = form_regions(module, target.hardware, policy=policy)
        module = hooks.require("lower_fused_regions")(module)
    module = hooks.run("prepare_pre_tir_proposal", lower_tuple_boxing(module))
    return hooks.require("tir_selection").propose(hoist_gated_projection_gates(module), target)


def lower_tir(module, target, hooks):
    module = hooks.require("tir_lowering").lower(hooks.run("prepare_tir_lowering", module), target)
    module = replace(module, dialect="semantic_tir")
    return fuse_bank_qkv_weights(canonicalize_packed_qkv_weights(module))


def align_storage(module, target, policy):
    return plan_storage_alignments(module, policy.registry, target.triton_implementation_model,
                                   capability=target.hardware.backend_capability)


def schedule_kernels(module, target, hooks, *, backend=None, pause=False):
    policy = hooks.require("tiling_policy")
    if module.metadata.get(PENDING) != "schedule":
        module = hooks.run("canonicalize_tir_weights", module)
        module = align_storage(module, target, policy)
        module = policy.propose(lower_tensor_subspans(module), target)
        if pause:
            return mark_pending(module, "schedule")
    module = policy.apply(clear_pending(module), target)
    module = hooks.run("canonicalize_tir_weights", module, final=True)
    kernels = selected_kernel_nodes(module)
    module = (target.plan_execution_programs(module, kernels) if backend is None
              else backend.plan_package(module, target, kernels))
    module = replace(module, metadata={
        **module.metadata,
        "launch_contract": {**module.metadata.get("launch_contract", {}), **target.plan_launch(module, kernels)},
    })
    return replace(module, metadata={
        **module.metadata, "codegen_package_plan": target.plan_codegen_package(module, kernels),
    })


def bufferize(module, _target, hooks, *, pinned_readonly_plan=None):
    policy = hooks.require("buffer_policy")
    placed = policy.plan_function_memory(module)
    return policy.bufferize(placed, pinned_readonly_plan=pinned_readonly_plan)


def schedule_sync(module, _target, hooks):
    module = materialize_execution_functions(module)
    module = hooks.require("buffer_policy").plan_memory_synchronization(module)
    return lower_transfer_pipeline_regions(module)
