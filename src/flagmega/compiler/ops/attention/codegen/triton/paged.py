# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Schedule admission for native ragged paged attention."""

from os import environ

from flagmega.compiler.core.codegen.triton.synthesizer import native_call_recipe
from flagmega.compiler.core.codegen.triton.templates import register_triton_template_recipes
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.errors import CodegenError
from flagmega.ir import DType, logical_type, tensor_type
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify
from flagmega.ir.types.dim_expr import ceil_div

_SM120_TEMPLATE_ROOT = "kernels/attention/ragged_paged_attention/platforms/nvidia/sm120"
_SM120_KERNELS = "flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120"
_FP8_DECODE_PHASES = {"split_k": "gqa_decode_fp8_split_k", "reduce": "gqa_decode_fp8_reduce"}
register_triton_template_recipes({
    f"{_SM120_TEMPLATE_ROOT}/flash_paged_fp8.py.jinja": native_call_recipe(
        "ragged_paged_attention", "sm120_flash_paged_fp8", f"{_SM120_KERNELS}.flash_paged_fp8",
        "flash_paged_fp8_sm120", prefix="native_arguments", use_kernel_decorator=True,
    ),
    f"{_SM120_TEMPLATE_ROOT}/gqa_decode_fp8.py.jinja": native_call_recipe(
        "ragged_paged_attention", "sm120_gqa_decode_fp8", f"{_SM120_KERNELS}.gqa_decode_fp8",
        phases=_FP8_DECODE_PHASES, use_kernel_decorator=True,
    ),
    f"{_SM120_TEMPLATE_ROOT}/gqa_decode_fp8_sparse.py.jinja": native_call_recipe(
        "ragged_paged_attention", "sm120_gqa_decode_fp8_sparse", f"{_SM120_KERNELS}.gqa_decode_fp8",
        phases={**_FP8_DECODE_PHASES, "select_pages": "gqa_decode_fp8_select_pages",
                "sparse_split_k": "gqa_decode_fp8_sparse_split_k"},
        use_kernel_decorator=True,
    ),
    f"{_SM120_TEMPLATE_ROOT}/flash_paged_nvfp4.py.jinja": native_call_recipe(
        "ragged_paged_attention", "sm120_flash_paged_nvfp4", f"{_SM120_KERNELS}.flash_paged_nvfp4",
        "flash_paged_nvfp4_sm120", prefix="native_arguments", use_kernel_decorator=True,
    ),
    f"{_SM120_TEMPLATE_ROOT}/gqa_decode_nvfp4.py.jinja": native_call_recipe(
        "ragged_paged_attention", "sm120_gqa_decode_nvfp4", f"{_SM120_KERNELS}.gqa_decode_nvfp4",
        phases={"split_k": "gqa_decode_nvfp4_split_k", "reduce": "gqa_decode_nvfp4_reduce"},
        use_kernel_decorator=True,
    ),
})


def _sparse_top_pages(variable):
    try:
        pages = int(environ.get(variable, "0"))
    except ValueError as error:
        raise CodegenError(f"{variable} must be 0 or an integer from 11 to 128.") from error
    if pages != 0 and not 11 <= pages <= 128:
        raise CodegenError(f"{variable} must be 0 or an integer from 11 to 128.")
    return pages


def _decode_workspaces(m_max, q_heads, splits, heads, sparse, *, packed_union=False):
    stats = (m_max, q_heads, splits)
    tensors = [
        ("gqa_partial_m", DType.FLOAT32, stats),
        ("gqa_partial_l", DType.FLOAT32, stats),
        ("gqa_partial_acc", DType.FLOAT32, (*stats, 256)),
    ]
    if sparse:
        tensors.append(("gqa_selected_pages", DType.INT32, (m_max, heads, sparse)))
    if packed_union:
        from flagmega.compiler.ops.attention.codegen.triton.workspaces import reserve_fp8_union_workspaces

        reserve_fp8_union_workspaces(lambda name, dtype, shape, _align: tensors.append((name, dtype, shape)),
                                     m_max, heads)
    return tuple({
        "name": name, "type": tensor_type(dtype, shape), "memory_space": "workspace",
        "alignment": 128, "lifetime": "invocation",
    } for name, dtype, shape in tensors)


def _allows_quantized_mma(node, config, head_dim):
    return (
        len(node.inputs) == 3 and node.attrs["layout"] == ("seq", "head", "dim")
        and node.attrs.get("probability_rounding") != "online_bf16"
        and config.kv_quant in ("int8_g64", "fp8_e4m3", "nvfp4_g16") and config.block_size % 64 == 0 and head_dim == 256
    )


def _matches_paged_quant(impl, config, native_quant):
    quant = impl.contract.get("paged_kv_quant")
    if config.kv_quant in ("fp8_e4m3", "nvfp4_g16"):
        return native_quant == quant == config.kv_quant
    return quant is None or quant == native_quant


def propose_gqa_decode_paged_attention(node, context, query, seq_axis, head_axis):
    from math import prod

    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal
    from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
        implementation_matches_hardware,
        is_portable_variant,
        select_scheduled_implementation,
    )
    from flagmega.contracts.schedule_solver import ScheduleProblem
    from flagmega.ir import VectorType

    hardware = getattr(context.target, "hardware", None)
    if hardware is None or len(node.inputs) > 4 or node.attrs.get("softmax_traversal") == "reverse":
        return None
    if node.attrs.get("layout") != ("seq", "head", "dim"):
        return None
    state_type = context.module.node_map[node.inputs[1]].type
    config = paged_attention_state_config_from_type(state_type)
    if config.num_seqs is not None and config.num_seqs.maximum != 1:
        return None
    if config.cache_dtype not in (DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32, DType.UINT8):
        return None
    query_scalar_dtype = query.dtype.elem_type if isinstance(query.dtype, VectorType) else query.dtype
    query_lanes = prod(query.dtype.lanes) if isinstance(query.dtype, VectorType) else 1
    if query_scalar_dtype not in (DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32):
        return None
    q_heads = query.shape[head_axis].fixed_value
    if q_heads < config.num_kv_heads or q_heads % config.num_kv_heads != 0:
        return None
    tokens_dim = query.shape[seq_axis]
    m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
    head_dim = query.shape[node.attrs["layout"].index("dim")].fixed_value * query_lanes
    # The packed INT8 kernel changes its split reduction with the active width.
    # Transactional verification must agree with the one-token decode path.
    width_invariant_int8 = config.kv_quant == "int8_g64" and is_transactional_verify(context.module.metadata)
    native_quant = config.kv_quant if (
        not width_invariant_int8
        and _allows_quantized_mma(node, config, head_dim) and q_heads == 8 * config.num_kv_heads
    ) else None
    sparse = 0
    if native_quant == "fp8_e4m3" and config.block_size == 256 and config.max_sequence_length > 32768:
        sparse = _sparse_top_pages("FLAGMEGA_DECODE_SPARSE_TOP_PAGES")
    impl, rule = select_scheduled_implementation(
        hardware,
        context.implementations("ragged_paged_attention", node=node),
        ScheduleProblem(
            "attention", m=m_max, n=head_dim, k=head_dim, dtype=query_scalar_dtype,
            fusion_role=f"paged_{native_quant}" if native_quant else None,
        ),
        predicate=lambda c: (
            c.contract.get("kernel_scheme") == "gqa_decode_int8"
            and bool(c.contract.get("sparse_decode")) == bool(sparse)
            and _matches_paged_quant(c, config, native_quant)
            and implementation_matches_hardware(c, hardware, dtype=query_scalar_dtype, head_dim=head_dim)
        ),
    )
    if impl is None or rule is None or is_portable_variant(impl.variant):
        return None
    params = {
        "tile_kv": int(rule.candidate.tile_n) if rule.candidate.tile_n > 0 else 32,
        "num_warps": int(rule.candidate.num_warps),
        "num_stages": int(rule.candidate.num_stages),
        "max_tokens": int(m_max),
        "tile_m": int(rule.candidate.tile_m),
    }
    if impl.contract.get("paged_kv_quant"):
        group = q_heads // config.num_kv_heads
        q_step = params["tile_m"] // group
        splits = int(impl.parameters["num_splits"])
        split_tasks = ceil_div(tokens_dim, q_step) * (config.num_kv_heads * splits)
        reduce_tasks = tokens_dim * (q_heads * (head_dim // 32))
        phases = []
        packed_union = (native_quant == "fp8_e4m3" and sparse == 32 and q_step == 8)
        if sparse:
            heads = config.num_kv_heads
            sparse_splits = int(impl.parameters["sparse_num_splits"])
            params["sparse_decode_top_pages"] = sparse
            if packed_union:
                groups = ceil_div(tokens_dim, 8)
                phases += [
                    ("select_pages", tokens_dim * heads, 4),
                    ("split_k", groups * (heads * (splits + 1)), 4),
                    ("sparse_split_k", groups * (heads * sparse_splits), 8),
                    ("reduce", reduce_tasks, 4),
                ]
            else:
                phases += [
                    ("select_pages", tokens_dim * heads, 4),
                    ("sparse_split_k", tokens_dim * (heads * sparse_splits), params["num_warps"]),
                    ("split_k", split_tasks, params["num_warps"]),
                    ("reduce", reduce_tasks, 4),
                ]
        else:
            phases += [("split_k", split_tasks, params["num_warps"]), ("reduce", reduce_tasks, 4)]
        params["native_phase_launch_recipes"] = tuple(
            (name, TaskLaunchRecipe(tasks, 1, "ordinary").to_data(), warps) for name, tasks, warps in phases
        )
        if native_quant == "nvfp4_g16" or sparse:
            params["workspaces"] = _decode_workspaces(
                m_max, q_heads, splits, config.num_kv_heads, sparse, packed_union=packed_union,
            )
    return _proposal((context.configure_implementation(impl, semantic_parameters=params),))


def propose_flash_paged_attention(node, context, query, seq_axis, head_axis):
    from math import prod

    from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
    from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
        implementation_matches_hardware,
        is_portable_variant,
        select_scheduled_implementation,
    )
    from flagmega.compiler.ops.attention.codegen.triton.schedule import bind_flash_attention_schedule
    from flagmega.contracts.schedule_solver import ScheduleProblem
    from flagmega.ir import VectorType

    hardware = getattr(context.target, "hardware", None)
    if hardware is None or len(node.inputs) > 4 or node.attrs.get("softmax_traversal") == "reverse":
        return None
    if len(node.inputs) == 4 and is_transactional_verify(context.module.metadata):
        return None
    state_type = context.module.node_map[node.inputs[1]].type
    config = paged_attention_state_config_from_type(state_type)
    if config.num_seqs is not None and config.num_seqs.maximum != 1:
        return None
    if config.cache_dtype not in (DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32, DType.UINT8):
        return None
    query_scalar_dtype = query.dtype.elem_type if isinstance(query.dtype, VectorType) else query.dtype
    query_lanes = prod(query.dtype.lanes) if isinstance(query.dtype, VectorType) else 1
    if query_scalar_dtype not in (DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32):
        return None
    tokens_dim = query.shape[seq_axis]
    m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
    head_dim = query.shape[node.attrs["layout"].index("dim")].fixed_value * query_lanes
    q_heads = query.shape[head_axis].fixed_value
    gqa_group = q_heads // config.num_kv_heads
    native_quant = config.kv_quant if (
        _allows_quantized_mma(node, config, head_dim) and q_heads == config.num_kv_heads * gqa_group
        and gqa_group in (4, 8, 16) and (tokens_dim.minimum or 0) >= 17
    ) else None
    impl, rule = select_scheduled_implementation(
        hardware,
        context.implementations("ragged_paged_attention", node=node),
        ScheduleProblem(
            "attention", m=m_max, n=head_dim, k=head_dim, dtype=query_scalar_dtype,
            fusion_role=f"paged_{native_quant}" if native_quant else None,
        ),
        predicate=lambda c: (
            c.contract.get("kernel_scheme") == "flash_attention"
            and _matches_paged_quant(c, config, native_quant)
            and implementation_matches_hardware(c, hardware, dtype=query_scalar_dtype, head_dim=head_dim)
        ),
    )
    if impl is None or rule is None or is_portable_variant(impl.variant):
        return None
    bound_impl, work, params = bind_flash_attention_schedule(
        impl, rule, tokens_dim, query.shape[head_axis].fixed_value, head_dim,
    )
    tile_m = int(params.get("flash_tile_m", 32))
    if gqa_group >= 4 and tile_m % gqa_group == 0:
        from flagmega.ir.types.dim_expr import ceil_div

        work = ceil_div(tokens_dim, tile_m // gqa_group) * config.num_kv_heads
    if native_quant in ("fp8_e4m3", "nvfp4_g16") and config.block_size == 256:
        params["sparse_top_pages"] = _sparse_top_pages("FLAGMEGA_FLASH_SPARSE_TOP_PAGES")
    return propose_ragged(
        node, context, "ragged_paged_attention", work, implementations=(bound_impl,), semantic_parameters=params,
    )


@register_fused_region_provider("paged_attention_gate")
def propose_paged_attention_gate(node, context, hint):
    """Reuse the native quantized attention schedules for the post-attention sigmoid gate."""
    from dataclasses import replace

    attn = next(op for op in node.attrs["region"].nodes if op.op == "nn.paged_attention")
    query = logical_type(context.module.node_map[node.inputs[0]].type)
    original = replace(attn, id=node.id)
    proposal = propose_gqa_decode_paged_attention(original, context, query, 0, 1)
    if proposal is None:
        proposal = propose_flash_paged_attention(original, context, query, 0, 1)
    return proposal
