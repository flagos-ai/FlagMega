# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Matmul catalog-loader and cost-model hooks."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

from flagmega.compiler.core.codegen.triton.cost_hooks import FamilyCostHooks, register_family_cost_hooks
from flagmega.compiler.core.codegen.triton.families.legacy_workload import CostContext, matmul_family_workload
from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
    register_schedule_fusion_role,
    register_schedule_op_kind,
    register_schedule_param_aliases,
)
from flagmega.compiler.core.codegen.triton.families.selection.loader import (
    register_catalog_adapter,
    register_catalog_grid_expander,
    register_host_descriptor_arguments,
)
from flagmega.compiler.core.codegen.triton.implementation import TritonImplementation

register_schedule_op_kind(
    ("math.matmul", "math.packed_dense_matmul", "nn.matmul_glu", "nn.quantized_matmul"),
    "matmul",
)
register_schedule_fusion_role("paired_swiglu", "gate_up_glu")
register_schedule_param_aliases(
    tile_n=("dp4a_tile_n", "mma_tile_n", "gemv_tile_n"),
    tile_k=("mma_tile_k", "gemv_tile_k"),
    num_warps=("dp4a_warps", "dp4a_num_warps"),
)
register_host_descriptor_arguments("dense_matmul", ("rhs",))
register_host_descriptor_arguments("dense_matmul_glu", ("gate_weight", "up_weight"))


@register_catalog_grid_expander("split_n_gemv")
def _expand_split_n_gemv_grid(grid, _env):
    max_grid_x = grid.get("max_grid_x")
    if max_grid_x is not None and (isinstance(max_grid_x, bool) or not isinstance(max_grid_x, int) or max_grid_x <= 0):
        raise ValueError(f"split_n_gemv max_grid_x must be a positive integer, got {max_grid_x!r}.")
    out: list[TritonImplementation] = []
    for dtype in grid["dtypes"]:
        for transpose_b in grid["transpose_b_values"]:
            suffix = "" if dtype == "float32" else f"_{dtype}"
            if not transpose_b:
                suffix += "_kn"
            output_dtype = {"required_output_dtype": dtype} if dtype == "float32" else {}
            contract = {
                "supports_local_row_loop": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "scalar",
                "distribution_kind": "canonical",
                "required_input_dtype": dtype,
                **output_dtype,
                "transpose_b": bool(transpose_b),
                "supports_task_launch_recipe": True,
                "requires_dynamic_mesh": True,
            }
            for tile_n, block_k, warps, evict in product(
                grid["tiles"], grid["block_ks"], grid["warps"], grid["evicts"],
            ):
                ev_suffix = "_ev" if evict else ""
                impl_id = f"tir.dense_matmul.split_n_gemv{suffix}_tn{tile_n}_bk{block_k}_w{warps}{ev_suffix}"
                tile_contract = {
                    **contract,
                    **({"requires_full_reduction_tiles": True} if block_k > 512 else {}),
                    **({"maximum_local_output_extent": max_grid_x * tile_n} if max_grid_x is not None else {}),
                }
                out.append(
                    TritonImplementation(
                        impl_id,
                        "dense_matmul",
                        "split_n_gemv",
                        {
                            "tile_n": tile_n,
                            "block_k": block_k,
                            "compute_num_warps": warps,
                            **({"exact_num_warps": warps} if warps < 4 else {}),
                            **({"eviction_policy": "evict_first"} if evict else {}),
                        },
                        tile_contract,
                        facts={"portable_triton": True, "required_codegen_backend": "triton"},
                    )
                )
    return tuple(out)


def _adapt_qkv_pipeline(impl, _cfg, env):
    if env.get("enable_qkv_pipeline") and impl.id == "tir.qkv_parallel_linear.packed_gemv_async_smem_pipeline":
        return replace(impl, priority=500)
    return impl


register_catalog_adapter(_adapt_qkv_pipeline)


def _dense_matmul_cycles(*, mem, compute, implementation, work, **_):
    if implementation.variant == "mma" and work.rows > 1:
        compute *= 0.75
    return mem, compute


def _wgmma_stage_cycles(*, mem, compute, implementation, topology, **_):
    if implementation.variant == "wgmma":
        mem += topology.grid_sync_cycles
    return mem, compute


def _prefer_packed_dense_priority(*, preferences, context, **_):
    if (isinstance(context, CostContext)
            and (context.node.op == "math.packed_dense_matmul"
                 or any(c.parameters.get("packed_layout") for c in context.candidates))):
        return min(preferences)[-1]
    return None


register_family_cost_hooks(
    "dense_matmul",
    hooks=FamilyCostHooks(
        workload=lambda **kw: matmul_family_workload(
            kw["family"], kw["inputs"], kw["shape"], kw["attrs"],
            kw["rows"], kw["read_bytes"], kw["write_bytes"], kw["width"],
        ),
        cycle_adjust=_dense_matmul_cycles,
        prefer_priority_candidate=_prefer_packed_dense_priority,
    ),
)
register_family_cost_hooks(
    "dense_matmul_glu",
    hooks=FamilyCostHooks(
        workload=lambda **kw: matmul_family_workload(
            kw["family"], kw["inputs"], kw["shape"], kw["attrs"],
            kw["rows"], kw["read_bytes"], kw["write_bytes"], kw["width"],
            extra_weight_input=True, dual_projection=True,
        ),
        prefer_priority_candidate=_prefer_packed_dense_priority,
    ),
)
register_family_cost_hooks(
    "interleaved_projection",
    hooks=FamilyCostHooks(
        workload=lambda **kw: matmul_family_workload(
            kw["family"], kw["inputs"], kw["shape"], kw["attrs"],
            kw["rows"], kw["read_bytes"], kw["write_bytes"], kw["width"],
        ),
    ),
)
register_family_cost_hooks(
    "qkv_parallel_linear",
    hooks=FamilyCostHooks(
        workload=lambda **kw: matmul_family_workload(
            kw["family"], kw["inputs"], kw["shape"], kw["attrs"],
            kw["rows"], kw["read_bytes"], kw["write_bytes"], kw["width"],
        ),
        prefer_priority_candidate=_prefer_packed_dense_priority,
    ),
)
register_family_cost_hooks(
    "kda_input_projection",
    "partitioned_linear",
    hooks=FamilyCostHooks(
        workload=lambda **kw: matmul_family_workload(
            kw["family"], kw["inputs"], kw["shape"], kw["attrs"],
            kw["rows"], kw["read_bytes"], kw["write_bytes"], kw["width"],
        ),
        cycle_adjust=_wgmma_stage_cycles,
    ),
)
