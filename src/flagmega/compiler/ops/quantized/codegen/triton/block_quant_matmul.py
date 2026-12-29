# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Orthogonal block-quantized matrix multiplication parameters."""

from dataclasses import dataclass, replace
from typing import Literal

from flagmega.compiler.core.codegen.triton.families.bindings.common import register_builtin_family_encoder
from flagmega.compiler.core.codegen.triton.formats import BlockFormatTrait
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _pointer, _static_shape
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent


@dataclass(frozen=True)
class BlockQuantMatmulFamily:
    format_trait: BlockFormatTrait
    arity: int
    q8_source: Literal["inline", "smem_coop", "hoisted_global"]
    transport: Literal["direct", "cp_async", "tma"]
    epilogue: Literal["identity", "silu_mul", "quadrant_gate"]
    tile_n: int
    num_warps: int
    default_maxnreg: int | None

    def build(self, implementation):
        """Attach family metadata while retaining its selected kernel ABI."""
        facts = dict(implementation.facts)
        facts["block_quant_matmul"] = {
            "encoding": self.format_trait.encoding, "arity": self.arity,
            "q8_source": self.q8_source, "transport": self.transport,
            "epilogue": self.epilogue, "tile_n": self.tile_n,
            "num_warps": self.num_warps,
        }
        if self.default_maxnreg is not None:
            facts["default_maxnreg"] = self.default_maxnreg
        return replace(implementation, facts=facts)


def block_quant_matmul_family(format_trait: BlockFormatTrait, arity: int,
                              q8_source: Literal["inline", "smem_coop", "hoisted_global"],
                              transport: Literal["direct", "cp_async", "tma"],
                              epilogue: Literal["identity", "silu_mul", "quadrant_gate"],
                              tile_n: int, num_warps: int,
                              default_maxnreg: int | None = None) -> BlockQuantMatmulFamily:
    if arity not in (1, 2) or tile_n <= 0 or num_warps not in (1, 2, 4, 8, 16, 32):
        raise ValueError("Invalid block matrix multiplication geometry")
    return BlockQuantMatmulFamily(format_trait, arity, q8_source, transport, epilogue,
                                  tile_n, num_warps, default_maxnreg)


@register_builtin_family_encoder('quantize_nvfp4')
def quantize_nvfp4_call(raw):
    source = raw["inputs"][0]["buffers"][0]
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    codes, scales = out_bufs[0], out_bufs[1]
    params = raw["parameters"]
    per_tensor_scale = bool(params.get("per_tensor_scale", False))
    ag_ptr = _pointer(out_bufs[2]) if per_tensor_scale else None
    rows, src_k = _static_shape(source["abi"], "local_capacity_shape")
    sem = raw.get("semantic_attrs", {})
    swiglu = bool(sem.get("swiglu", False))
    k = src_k // 2 if swiglu else src_k
    gate_first = bool(sem.get("gate_first", True))
    rows_per_cta = int(params.get("rows_per_cta", 8))
    groups_per_tile = int(params.get("groups_per_tile", 32))
    groups_k = k // 16
    unmasked = (
        not source["abi"].get("active_shape_data") and rows % rows_per_cta == 0 and groups_k % groups_per_tile == 0
    )
    return {
        "k": k, "swiglu": swiglu, "per_tensor_scale": per_tensor_scale, "ag_ptr": ag_ptr,
        "gate_pair_offset": 0 if gate_first else k // 2, "up_pair_offset": k // 2 if gate_first else 0,
        "rows_per_cta": rows_per_cta, "groups_per_tile": groups_per_tile,
        "tiles_k": -(-groups_k // groups_per_tile), "unmasked": unmasked,
        "tokens": emit_active_extent(source["abi"], 0),
        "source_ptr": _pointer(source), "source_row_stride": source["abi"]["scalar_storage_strides"][0],
        "codes_ptr": _pointer(codes), "scales_ptr": _pointer(scales),
    }


@register_builtin_family_encoder('quantize_q8_1')
def quantize_q8_1_call(raw):
    params = raw["parameters"]
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    packed, scales = out_bufs[0], out_bufs[1]
    scheme = params.get("kernel_scheme")
    is_norm = scheme in ("rms_norm_q8", "add_rms_norm_q8")
    source = raw["inputs"][0]["buffers"][0]
    _, k = _static_shape(source["abi"], "local_capacity_shape")
    common = {
        "k": k, "tokens": emit_active_extent(source["abi"], 0),
        "exact_div": bool(params.get("exact_div", False)),
        "source_ptr": _pointer(source), "source_row_stride": source["abi"]["scalar_storage_strides"][0],
        "packed_ptr": f"({_pointer(packed)}).to(tl.pointer_type(tl.uint32))",
        "packed_row_stride": packed["abi"]["scalar_storage_strides"][0] // 4,
        "scales_ptr": _pointer(scales), "scales_row_stride": scales["abi"]["scalar_storage_strides"][0],
    }
    if is_norm:
        sem = raw.get("semantic_attrs", {})
        is_add = scheme == "add_rms_norm_q8"
        extra = {}
        if is_add:
            addend, res = raw["inputs"][1]["buffers"][0], out_bufs[2]
            extra = {
                "addend_ptr": _pointer(addend), "addend_row_stride": addend["abi"]["scalar_storage_strides"][0],
                "res_ptr": _pointer(res), "res_row_stride": res["abi"]["scalar_storage_strides"][0],
            }
        return {
            **common, **extra, "num_warps": int(params.get("compute_num_warps", 8)),
            "weight_ptr": _pointer(raw["inputs"][2 if is_add else 1]["buffers"][0]),
            "epsilon": repr(float(sem.get("epsilon", 0.0))), "weight_bias": repr(float(sem.get("weight_bias", 0.0))),
            "fp32_scale_mul": bool(sem.get("fp32_scale_mul", False)),
        }
    num_warps = int(params.get("compute_num_warps", 4))
    groups_per_cta = 4 * num_warps
    return {
        **common, "num_warps": num_warps, "groups_per_cta": groups_per_cta,
        "tiles_k": -(-(k // 32) // groups_per_cta), "wide_source": source["abi"]["scalar_dtype"] == "float32",
    }


def bind_phased_quant_rule(impl, rule, scheme: str, k: int, params: dict):
    """Bind multi-phase SM120 Q6_K or Q8_0 schedule rules."""
    if scheme == "q6_k_dp4a_m8":
        if k % 512 != 0:
            return None
        return impl, None, {
            **params, "kernel_scheme": scheme, "tile_n": rule.candidate.tile_n,
            "compute_num_warps": rule.candidate.num_warps,
        }
    if scheme == "q6_k_int8_mma":
        if k % 256 != 0:
            return None
        return impl, None, {
            **params, "kernel_scheme": scheme,
            "mma_tile_m": rule.candidate.tile_m, "mma_tile_n": rule.candidate.tile_n,
            "mma_tile_k": 64, "mma_num_stages": 3,
            "compute_num_warps": rule.candidate.num_warps,
        }
    if scheme == "q8_dp4a_m8":
        if k % 1024 != 0:
            return None
        return impl, None, {
            **params, "kernel_scheme": scheme, "tile_n": rule.candidate.tile_n,
            "compute_num_warps": rule.candidate.num_warps,
        }
    if scheme == "q8_int8_mma":
        if k % 2048 != 0:
            return None
        return impl, None, {
            **params, "kernel_scheme": scheme,
            "mma_tile_m": rule.candidate.tile_m, "mma_tile_n": rule.candidate.tile_n,
            "mma_tile_k": rule.candidate.tile_k, "mma_num_stages": rule.candidate.num_stages,
            "compute_num_warps": rule.candidate.num_warps,
        }
    return None


def encode_q6_k_phased_call(raw, scheme: str, source, result, width: int, k: int):
    """Build multi-phase SM120 Q6_K DP4A or INT8-TC call descriptors."""
    from flagmega.compiler.core.codegen.triton.families.bindings.common import _triton_dtype
    from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer

    params = raw["parameters"]
    codes = _buffer(raw, "inputs", "rhs")
    tokens = emit_active_extent(result["abi"], 0)
    out_dtype = _triton_dtype(str(result["abi"]["scalar_dtype"]))
    if scheme == "q6_k_dp4a_m8":
        tile_n = int(params.get("tile_n", 8))
        warps = int(params.get("compute_num_warps", 4))
        rows_cap = _static_shape(result["abi"], "local_capacity_shape")[0]
        groups = max(1, -(-rows_cap // 8))
        tiles_n = -(-width // tile_n)
        return {
            "width": width, "k": k, "tile_n": tile_n, "groups": groups, "warps": warps,
            "tokens": tokens, "output_dtype": out_dtype,
            "source_ptr": _pointer(source),
            "source_row_stride": source["abi"]["scalar_storage_strides"][0],
            "weight_ptr": _pointer(codes),
            "output_ptr": _pointer(result),
            "output_row_stride": result["abi"]["scalar_storage_strides"][0],
            "q8_codes_ptr": _pointer(_buffer(raw, "workspaces", "q8_codes")),
            "q8_scales_ptr": _pointer(_buffer(raw, "workspaces", "q8_scales")),
            "native_phases": (
                ("prep", (k // 128, groups, 1), 4, None),
                ("dp4a", (tiles_n, 1, 1), warps, None),
            ),
        }
    bm = int(params.get("mma_tile_m", 128))
    bn = int(params.get("mma_tile_n", 128))
    bk = int(params.get("mma_tile_k", 64))
    stages = int(params.get("mma_num_stages", 3))
    warps = int(params.get("compute_num_warps", 8))
    return {
        "width": width, "k": k, "tile_m": bm, "tile_n": bn, "tile_k": bk,
        "num_stages": stages, "tokens": tokens, "output_dtype": out_dtype,
        "source_ptr": _pointer(source),
        "source_row_stride": source["abi"]["scalar_storage_strides"][0],
        "weight_ptr": _pointer(codes),
        "output_ptr": _pointer(result),
        "output_row_stride": result["abi"]["scalar_storage_strides"][0],
        "dense_value_ptr": _pointer(_buffer(raw, "workspaces", "dense_value")),
        "dense_weight_ptr": _pointer(_buffer(raw, "workspaces", "dense_weight")),
        "native_phases": (
            ("unpack", (216, 1, 1), 4, None),
            ("mma", (216, 1, 1), warps, None),
        ),
    }


from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider


@register_fused_region_provider("q6_k_swiglu")
def propose_q6_k_swiglu(node, context, hint):
    """Select an SM120 fused Q6_K Gate+Up SwiGLU implementation."""
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal
    from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
        is_portable_variant,
        select_scheduled_implementation,
    )
    from flagmega.contracts.schedule_solver import ScheduleProblem
    from flagmega.ir import logical_type

    hardware = getattr(context.target, "hardware", None)
    if hardware is None or context.codegen_backend not in (None, "triton"):
        return None
    x_t = logical_type(context.module.node_map[node.inputs[0]].type)
    out_t = logical_type(node.type)
    m_dim = x_t.shape[0]
    m_max = m_dim.fixed_value if m_dim.is_fixed else (m_dim.maximum or 1)
    k = int(hint["hidden_size"])
    width = int(hint["intermediate_size"])
    candidates = context.implementations("q6_k_swiglu", node=node)
    if not candidates:
        return None
    problem = ScheduleProblem(
        "matmul", m=m_max, n=width, k=k, dtype=x_t.dtype, output_dtype=out_t.dtype,
        weight_encoding="q6_k", fusion_role="q6_k_swiglu",
    )
    impl, rule = select_scheduled_implementation(
        hardware, candidates, problem,
        predicate=lambda c: c.contract.get("weight_encoding") == "q6_k",
        allow_portable=False,
    )
    if impl is None or rule is None or is_portable_variant(impl.variant):
        return None
    scheme = impl.contract.get("kernel_scheme")
    bound = bind_phased_quant_rule(impl, rule, scheme, k, {"gate_first": bool(hint.get("gate_first", True))})
    if bound is None:
        return None
    chosen_impl, _, params = bound
    return _proposal((context.configure_implementation(chosen_impl, semantic_parameters=params),))


@register_builtin_family_encoder("q6_k_swiglu")
def q6_k_swiglu_call(raw):
    source = raw["inputs"][0]["buffers"][0]
    weight = raw["inputs"][1]["buffers"][0]
    result = raw["outputs"][0]["buffers"][0]
    params = raw["parameters"]
    scheme = params.get("kernel_scheme")
    _, width = _static_shape(result["abi"], "local_capacity_shape")
    _, k = _static_shape(source["abi"], "local_capacity_shape")
    raw_view = {
        **raw,
        "inputs": [
            {"formal": "lhs", "buffers": [source]},
            {"formal": "rhs", "buffers": [weight]},
        ],
    }
    encoded = encode_q6_k_phased_call(raw_view, scheme, source, result, width, k)
    return {
        **encoded,
        "paired_swiglu": True,
        "gate_first": bool(params.get("gate_first", True)),
        "unpack_width": width * 2,
    }


@register_fused_region_provider("q6_k_split")
def propose_q6_k_split(node, context, hint):
    """Select an SM120 fused Q6_K multi-output column-split implementation."""
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal
    from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
        is_portable_variant,
        select_scheduled_implementation,
    )
    from flagmega.contracts.schedule_solver import ScheduleProblem
    from flagmega.ir import TupleType, logical_type

    hardware = getattr(context.target, "hardware", None)
    if hardware is None or context.codegen_backend not in (None, "triton") or not isinstance(node.type, TupleType):
        return None
    x_t = logical_type(context.module.node_map[node.inputs[0]].type)
    out0_t = logical_type(node.type.fields[0])
    m_dim = x_t.shape[0]
    m_max = m_dim.fixed_value if m_dim.is_fixed else (m_dim.maximum or 1)
    k = int(hint["hidden_size"])
    width = int(hint["total_width"])
    candidates = context.implementations("q6_k_split", node=node)
    if not candidates:
        return None
    problem = ScheduleProblem(
        "matmul", m=m_max, n=width, k=k, dtype=x_t.dtype, output_dtype=out0_t.dtype,
        weight_encoding="q6_k", fusion_role="q6_k_split",
    )
    impl, rule = select_scheduled_implementation(
        hardware, candidates, problem,
        predicate=lambda c: c.contract.get("weight_encoding") == "q6_k",
        allow_portable=False,
    )
    if impl is None or rule is None or is_portable_variant(impl.variant):
        return None
    scheme = impl.contract.get("kernel_scheme")
    extra = {"total_width": width, "split_ends": tuple(int(v) for v in hint["split_ends"])}
    bound = bind_phased_quant_rule(impl, rule, scheme, k, extra)
    if bound is None:
        return None
    chosen_impl, _, params = bound
    return _proposal((context.configure_implementation(chosen_impl, semantic_parameters=params),))


@register_builtin_family_encoder("q6_k_split")
def q6_k_split_call(raw):
    source = raw["inputs"][0]["buffers"][0]
    weight = raw["inputs"][1]["buffers"][0]
    outs = [item["buffers"][0] for item in raw["outputs"]]
    params = raw["parameters"]
    scheme = params.get("kernel_scheme")
    _, k = _static_shape(source["abi"], "local_capacity_shape")
    split_ends = tuple(int(v) for v in params["split_ends"])
    total_width = int(params["total_width"])
    raw_view = {
        **raw,
        "inputs": [{"formal": "lhs", "buffers": [source]}, {"formal": "rhs", "buffers": [weight]}],
    }
    encoded = encode_q6_k_phased_call(raw_view, scheme, source, outs[0], total_width, k)
    padded = [outs[i] if i < len(outs) else outs[0] for i in range(4)]
    s = [split_ends[i] if i < len(split_ends) else total_width for i in range(3)]
    return {
        **encoded,
        "num_splits": len(outs),
        "split1": s[0], "split2": s[1], "split3": s[2],
        "out1_ptr": _pointer(padded[1]), "out1_stride": padded[1]["abi"]["scalar_storage_strides"][0],
        "out2_ptr": _pointer(padded[2]), "out2_stride": padded[2]["abi"]["scalar_storage_strides"][0],
        "out3_ptr": _pointer(padded[3]), "out3_stride": padded[3]["abi"]["scalar_storage_strides"][0],
    }


def encode_q8_phased_call(raw, scheme: str, source, result, width: int, k: int):
    """Build multi-phase SM120 q8_0 DP4A or INT8-TC call descriptors."""
    from flagmega.compiler.core.codegen.triton.families.bindings.common import _triton_dtype
    from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer

    params = raw["parameters"]
    codes = _buffer(raw, "inputs", "rhs", 0)
    scales = _buffer(raw, "inputs", "rhs", 1)
    tokens = emit_active_extent(result["abi"], 0)
    out_dtype = _triton_dtype(str(result["abi"]["scalar_dtype"]))
    if scheme == "q8_dp4a_m8":
        warps = int(params.get("compute_num_warps", 4))
        rows_cap = _static_shape(result["abi"], "local_capacity_shape")[0]
        groups = max(1, -(-rows_cap // 8))
        tiles_n = -(-width // 4)
        return {
            "width": width, "k": k, "groups": groups, "warps": warps,
            "tokens": tokens, "output_dtype": out_dtype,
            "source_ptr": _pointer(source),
            "source_row_stride": source["abi"]["scalar_storage_strides"][0],
            "weight_ptr": _pointer(codes),
            "scale_ptr": _pointer(scales),
            "output_ptr": _pointer(result),
            "output_row_stride": result["abi"]["scalar_storage_strides"][0],
            "q8_codes_ptr": _pointer(_buffer(raw, "workspaces", "q8_codes")),
            "q8_scales_ptr": _pointer(_buffer(raw, "workspaces", "q8_scales")),
            "native_phases": (
                ("prep", (k // 128, groups, 1), 4, None),
                ("dp4a", (tiles_n, 1, 1), warps, None),
            ),
        }
    bm = int(params.get("mma_tile_m", 64))
    bn = int(params.get("mma_tile_n", 64))
    bk = int(params.get("mma_tile_k", 128))
    stages = int(params.get("mma_num_stages", 2))
    warps = int(params.get("compute_num_warps", 4))
    return {
        "width": width, "k": k, "tile_m": bm, "tile_n": bn, "tile_k": bk,
        "num_stages": stages, "tokens": tokens, "output_dtype": out_dtype,
        "source_ptr": _pointer(source),
        "source_row_stride": source["abi"]["scalar_storage_strides"][0],
        "weight_ptr": _pointer(codes),
        "scale_ptr": _pointer(scales),
        "output_ptr": _pointer(result),
        "output_row_stride": result["abi"]["scalar_storage_strides"][0],
        "hc_x_i8_ptr": _pointer(_buffer(raw, "workspaces", "hc_x_i8")),
        "hc_x_sc_ptr": _pointer(_buffer(raw, "workspaces", "hc_x_sc")),
        "hc_w_i8_ptr": _pointer(_buffer(raw, "workspaces", "hc_w_i8")),
        "hc_w_sc_ptr": _pointer(_buffer(raw, "workspaces", "hc_w_sc")),
        "native_phases": (
            ("pack", (216, 1, 1), 4, None),
            ("mma", (216, 1, 1), warps, None),
        ),
    }


def encode_nvfp4_w4a4_call(raw, params, result, width: int, weight_global_scale: str):
    """Build SM120 W4A4 FP4 Tensor Core matmul call descriptor."""
    from flagmega.compiler.core.codegen.triton.families.bindings.common import _triton_dtype
    from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer

    a_codes = _buffer(raw, "inputs", "lhs", 0)
    a_scales = _buffer(raw, "inputs", "lhs", 1)
    act_global_scale = None
    if params.get("has_act_global_scale"):
        a_global = _buffer(raw, "inputs", "lhs", 2)
        act_global_scale = f"tl.load({_pointer(a_global)}).to(tl.float32)"
    codes = _buffer(raw, "inputs", "rhs", 0)
    scales = _buffer(raw, "inputs", "rhs", 1)
    rows, half_k = _static_shape(a_codes["abi"], "local_capacity_shape")
    k_logical = half_k * 2
    bm, bn, bk = params["mma_tile_m"], params["mma_tile_n"], params["mma_tile_k"]
    num_stages = params.get("mma_num_stages", 3)
    unmasked = not result["abi"].get("active_shape_data") and rows % bm == 0 and width % bn == 0
    num_warps = int(params.get("compute_num_warps", 4))
    reps = [bm // 16, bn // 8]
    wm, wn = 1, 1
    while wm * wn < num_warps:
        if reps[1] > reps[0]:
            wn *= 2
            reps[1] = max(1, reps[1] // 2)
        else:
            wm *= 2
            reps[0] = max(1, reps[0] // 2)
    return {
        "width": width, "k": k_logical, "tile_m": bm, "tile_n": bn, "tile_k": bk,
        "tiles_n": -(-width // bn), "mma_warps_m": wm, "mma_warps_n": wn,
        "num_stages": num_stages, "unmasked": unmasked,
        "tokens": emit_active_extent(result["abi"], 0),
        "a_codes_ptr": _pointer(a_codes), "a_scales_ptr": _pointer(a_scales),
        "weight_ptr": _pointer(codes), "scale_ptr": _pointer(scales),
        "output_ptr": _pointer(result), "output_row_stride": result["abi"]["scalar_storage_strides"][0],
        "output_dtype": _triton_dtype(str(result["abi"]["scalar_dtype"])),
        "weight_global_scale": weight_global_scale, "act_global_scale": act_global_scale,
    }
