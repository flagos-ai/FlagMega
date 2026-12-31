# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Attention catalog-loader, transactional-verify, and cost-model hooks."""

from __future__ import annotations

from dataclasses import replace
from math import ceil, prod

from flagmega.compiler.core.codegen.triton.cost_hooks import (
    FamilyCostHooks,
    register_family_cost_hooks,
    register_op_grid_hook,
)
from flagmega.compiler.core.codegen.triton.families.legacy_workload import _shape
from flagmega.compiler.core.codegen.triton.families.selection.core import register_transactional_verify_family
from flagmega.compiler.core.codegen.triton.families.selection.loader import register_catalog_adapter
from flagmega.ir import local_tensor_type
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_of
from flagmega.ir.tir.kernels.microkernel_registry import MicroKernelCostContext

register_transactional_verify_family(
    "update_paged_attention_kv_cache",
    "update_paged_attention_kv_cache_pair",
    "qsa_indexer",
)


def _adapt_rotary_trig(impl, cfg, env):
    if cfg.bounded_accurate_trig and env.get("hopper_decode", True) and impl.family == "rotary_embedding":
        return replace(impl, parameters={**impl.parameters, "bounded_accurate_trig": True})
    return impl


register_catalog_adapter(_adapt_rotary_trig)


def _rms_norm_rope_grid(*, value, **_):
    shape = _shape(value)
    return shape[-2] if len(shape) >= 2 else None


register_op_grid_hook("nn.rms_norm_rope", _rms_norm_rope_grid)


def _paged_gated_combine_memory(*, mem, params, context, **_):
    if not isinstance(context, MicroKernelCostContext):
        return mem
    dispatch = kernel_dispatch_of(context.function)
    out = local_tensor_type(context.function.parameter_map[dispatch.outputs[0]].type)
    extent = prod(_shape(out))
    tile = params["elements_per_program"]
    return mem * ceil(extent / tile) * tile / extent


register_family_cost_hooks(
    "paged_attention_gated_combine",
    hooks=FamilyCostHooks(memory_adjust=_paged_gated_combine_memory),
)
