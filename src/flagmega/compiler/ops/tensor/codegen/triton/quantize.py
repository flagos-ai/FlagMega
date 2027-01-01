# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantized tensor weight-load helpers and activation-quantization Triton lowering."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import register_builtin_family_encoder
from flagmega.compiler.core.codegen.triton.families.selection.workspaces import register_workspace_calculator
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer, _pointer, _static_shape
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.compiler.core.codegen.triton.traits.quant_dequant import quant_affine_minimum_trait, quant_dequant_trait
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.errors import CodegenError
from flagmega.ir import DType, Node, QuantizedTensorType, TupleType
from flagmega.ir.formats.weight_storage import NVFP4_GLOBAL_SCALE
from flagmega.ir.types.dim_expr import ceil_div


def quantized_weight_parameters(weight):
    if weight.op != "tensors.quantize" or "logical_width" not in weight.attrs:
        raise CodegenError("Quantized kernels require explicit pre-encoded weight operands.", node_id=weight.id)
    encoding = weight.attrs.get("native_encoding", weight.type.encoding.name).lower()
    return {
        "encoding": encoding,
        "block_elements": weight.type.encoding.block_elements,
        "scale_block": weight.attrs.get("scale_block"),
        "dequant_dtype": weight.attrs.get("dequant_dtype"),
        "global_scale": weight.attrs.get("global_scale", 1.0),
        "tensor_scale": len(weight.inputs) > 2,
        "swizzled_scales": weight.type.layout.kind == "swizzled_mma",
    }


def _address(buffer, coordinates):
    return f"{_pointer(buffer)} + ({emit_local_scalar_offset(buffer['abi'], coordinates)})"


def weight_load(raw, formal, width, k, *, expert=None, affine_minimum=False):
    params = raw["parameters"]
    codes = _buffer(raw, "inputs", formal)
    rows = ("_fm_col[:, None]", "_fm_k[None, :]")
    dims = rows if expert is None else (expert, *rows)
    scale_block = params["scale_block"]
    encoding = params["encoding"]
    if scale_block is None:
        try:
            trait = quant_affine_minimum_trait(encoding) if affine_minimum else quant_dequant_trait(encoding)
        except KeyError as error:
            raise CodegenError(f"No Triton dequantization trait for {encoding!r}.") from error
        row = rows[0] if expert is None else f"({expert} * {width} + {rows[0]})"
        return trait.load(_pointer(codes), row, rows[1], "_fm_live", k), "\n".join((*trait.imports, trait.definition()))
    if affine_minimum:
        raise CodegenError("Affine minimum correction requires native GGUF weight headers.")

    block_n, block_k = scale_block
    scales = _buffer(raw, "inputs", formal, 1)
    scale_dims = (*dims[:-2], f"({rows[0]} // {block_n})", f"({rows[1]} // {block_k})")
    scale = f"tl.load({_address(scales, scale_dims)}, _fm_live, 0)"
    if encoding == "nvfp4":
        ptr = _address(codes, (*dims[:-1], f"({rows[1]} // 2)"))
        byte = f"tl.load({ptr}, _fm_live, 0).to(tl.int32)"
        code = f"(({byte} >> (4 * ({rows[1]} % 2))) & 15)"
        helper = (
            "from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.fp4_dequant "
            "import decode_e2m1"
        )
        decoded = f"decode_e2m1({code}) * {scale}.to(tl.float8e4nv, bitcast=True).to(tl.float32)"
        if params["tensor_scale"]:
            global_scale = _buffer(raw, "inputs", formal, 2)
            coordinate = ("0", "0") if expert is None else (expert, "0", "0")
            decoded = f"({decoded}) * tl.load({_address(global_scale, coordinate)})"
        else:
            decoded = f"({decoded}) * {NVFP4_GLOBAL_SCALE!r}"
    else:
        dtype = codes["abi"]["scalar_dtype"]
        padding = "0.0" if dtype == DType.FLOAT8_E4M3FN else "0"
        value = f"tl.load({_address(codes, dims)}, _fm_live, {padding})"
        if dtype == "uint8":
            value += ".to(tl.int8, bitcast=True)"
        decoded, helper = f"{value}.to(tl.float32) * {scale}.to(tl.float32)", ""
    if dtype := params["dequant_dtype"]:
        dtype = {"bfloat16": "tl.bfloat16", "float16": "tl.float16", "float32": "tl.float32"}[dtype]
        decoded = f"({decoded}).to({dtype}).to(tl.float32)"
    return f"({decoded}) * {params['global_scale']!r}", helper


@register_fused_region_provider("quantize_nvfp4", "rms_norm_nvfp4", "rms_norm_gate_nvfp4")
def propose_quantize_nvfp4_region(node: Node, context, hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal, propose_ragged

    kind = hint.get("fusion_kind", "quantize_nvfp4")
    impls = context.implementations("quantize_nvfp4", node=node)
    impl = next((item for item in impls if kind in item.contract.get("fusion_kinds", ())), None)
    q_type = node.type.fields[0] if isinstance(node.type, TupleType) else node.type
    if impl is None or not isinstance(q_type, QuantizedTensorType):
        return None
    tokens_dim, k_dim = q_type.shape
    if kind in ("rms_norm_nvfp4", "rms_norm_gate_nvfp4"):
        return propose_ragged(
            node, context, "quantize_nvfp4", tokens_dim, implementations=(impl,), semantic_parameters={
                "compute_num_warps": 4, "kernel_scheme": "rms_norm_nvfp4",
                "has_gate": kind == "rms_norm_gate_nvfp4", "epsilon": float(hint["epsilon"]),
                "weight_bias": float(hint["weight_bias"]), "fp32_scale_mul": bool(hint["fp32_scale_mul"]),
            },
        )
    k = k_dim.fixed_value
    per_tensor = bool(hint.get("per_tensor_scale", False))
    groups_per_cta = int(hint.get("groups_per_cta", 64))
    quant_num_warps = int(hint.get("quant_num_warps", 4))
    m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
    amax_p = 256 if m_max * k >= 2**22 else 128
    params: dict[str, object] = {
        "groups_per_cta": groups_per_cta,
        "compute_num_warps": quant_num_warps,
        "per_tensor_scale": per_tensor,
        "amax_partials": amax_p,
    }
    if per_tensor:
        return _proposal((context.configure_implementation(impl, semantic_parameters=params),))
    work = ceil_div(tokens_dim * (k // 16), groups_per_cta)
    return propose_ragged(
        node, context, "quantize_nvfp4", work, implementations=(impl,), semantic_parameters=params,
    )


@register_workspace_calculator("quantize_nvfp4")
def _reserve_quantize_nvfp4_workspaces(*, candidate, workspace, **_):
    if not candidate.parameters.get("per_tensor_scale"):
        return
    amax_p = int(candidate.parameters.get("amax_partials", 128))
    workspace("amax_partials", DType.FLOAT32, (amax_p,), 128)


@register_fused_region_provider("quantize_q8_1", "rms_norm_q8_1", "add_rms_norm_q8_1", "dual_rms_norm_q8_1")
def propose_quantize_q8_1_region(node: Node, context, hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

    kind = str(hint.get("fusion_kind", ""))
    impls = context.implementations("quantize_q8_1", node=node)
    impl = next((i for i in impls if kind in i.contract.get("fusion_kinds", ())), None)
    if impl is None:
        return None
    q_t = node.type.fields[0] if isinstance(node.type, TupleType) else node.type
    if not isinstance(q_t, QuantizedTensorType):
        return None
    tokens_dim, k_dim = q_t.shape
    k = k_dim.fixed_value
    warps = int(hint.get("compute_num_warps", 4 if kind == "quantize_q8_1" else 8))
    scheme = impl.contract.get("kernel_scheme")
    if kind == "quantize_q8_1":
        work = tokens_dim * -(-(k // 32) // (4 * warps))
        params = {"compute_num_warps": warps, "exact_div": bool(hint.get("exact_div", False))}
    elif kind == "dual_rms_norm_q8_1":
        work = tokens_dim * 2
        params = {"compute_num_warps": warps}
    else:
        work = tokens_dim
        params = {"compute_num_warps": warps}
    if scheme is not None:
        params["kernel_scheme"] = scheme
    return propose_ragged(node, context, "quantize_q8_1", work, implementations=(impl,), semantic_parameters=params)


@register_builtin_family_encoder("quantize_nvfp4", category="tensor")
def quantize_nvfp4_call(raw):
    source = raw["inputs"][0]["buffers"][0]
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    codes, scales = out_bufs[0], out_bufs[1]
    params = raw["parameters"]
    rows, src_k = _static_shape(source["abi"], "local_capacity_shape")
    tokens_expr = emit_active_extent(source["abi"], 0)
    if params.get("kernel_scheme") == "rms_norm_nvfp4":
        norm_call = {
            "source_ptr": _pointer(source), "source_row_stride": source["abi"]["scalar_storage_strides"][0],
            "weight_ptr": _pointer(raw["inputs"][1]["buffers"][0]),
            "codes_ptr": _pointer(codes), "scales_ptr": _pointer(scales), "tokens": tokens_expr, "k": src_k,
            "epsilon": repr(params["epsilon"]), "weight_bias": repr(params["weight_bias"]),
            "fp32_scale_mul": params["fp32_scale_mul"],
        }
        if params["has_gate"]:
            norm_call.update(
                gate_weight_ptr=_pointer(raw["inputs"][2]["buffers"][0]), gate_out_ptr=_pointer(out_bufs[2]),
                gate_out_stride=out_bufs[2]["abi"]["scalar_storage_strides"][0],
            )
        return norm_call
    per_tensor_scale = bool(params.get("per_tensor_scale", False))
    ag_ptr = _pointer(out_bufs[2]) if per_tensor_scale else "None"
    sem = raw.get("semantic_attrs", {})
    swiglu = bool(sem.get("swiglu", False))
    k = src_k // 2 if swiglu else src_k
    gate_first = bool(sem.get("gate_first", True))
    groups_per_cta = int(params.get("groups_per_cta", 64))
    warps = int(params.get("compute_num_warps", 4))
    amax_p = int(params.get("amax_partials", 128))
    groups_k = k // 16
    even_groups = not source["abi"].get("active_shape_data") and (rows * groups_k) % groups_per_cta == 0
    call: dict[str, object] = {
        "k": k, "swiglu": swiglu, "per_tensor_scale": per_tensor_scale, "ag_ptr": ag_ptr,
        "gate_pair_offset": 0 if gate_first else k // 2, "up_pair_offset": k // 2 if gate_first else 0,
        "groups_per_cta": groups_per_cta, "num_warps": warps, "amax_p": amax_p, "amax_tile": 1024,
        "even_groups": even_groups,
        "total_elems": f"(({tokens_expr}) * {k})",
        "total_groups": f"(({tokens_expr}) * {groups_k})",
        "source_ptr": _pointer(source),
        "swiglu_scales": _pointer(raw["inputs"][1]["buffers"][0]) if sem.get("scaled_swiglu") else None,
        "codes_ptr": _pointer(codes), "scales_ptr": _pointer(scales),
        "amax_partials_ptr": _pointer(_buffer(raw, "workspaces", "amax_partials")) if per_tensor_scale else "None",
    }
    if per_tensor_scale:
        grid_q = max(1, -(-(rows * groups_k) // groups_per_cta))
        call["native_phases"] = (
            ("amax", (amax_p, 1, 1), 4, None),
            ("quant", (grid_q, 1, 1), warps, None),
        )
    return call


@register_builtin_family_encoder("quantize_q8_1", category="tensor")
def quantize_q8_1_call(raw):
    params = raw["parameters"]
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    packed, scales = out_bufs[0], out_bufs[1]
    scheme = params.get("kernel_scheme")
    if scheme == "dual_rms_norm_q8":
        sem = raw.get("semantic_attrs", {})
        src0 = raw["inputs"][0]["buffers"][0]
        w0 = raw["inputs"][1]["buffers"][0]
        src1 = raw["inputs"][2]["buffers"][0]
        w1 = raw["inputs"][3]["buffers"][0]
        _, k_half = _static_shape(src0["abi"], "local_capacity_shape")
        return {
            "k_half": k_half,
            "tokens": emit_active_extent(src0["abi"], 0),
            "exact_div": bool(params.get("exact_div", False)),
            "num_warps": int(params.get("compute_num_warps", 8)),
            "src0_ptr": _pointer(src0), "src0_row_stride": src0["abi"]["scalar_storage_strides"][0],
            "w0_ptr": _pointer(w0),
            "src1_ptr": _pointer(src1), "src1_row_stride": src1["abi"]["scalar_storage_strides"][0],
            "w1_ptr": _pointer(w1),
            "packed_ptr": f"({_pointer(packed)}).to(tl.pointer_type(tl.uint32))",
            "packed_row_stride": packed["abi"]["scalar_storage_strides"][0] // 4,
            "scales_ptr": _pointer(scales), "scales_row_stride": scales["abi"]["scalar_storage_strides"][0],
            "eps0": repr(float(sem.get("epsilon_0", 0.0))), "wb0": repr(float(sem.get("weight_bias_0", 0.0))),
            "fp32_mul0": bool(sem.get("fp32_scale_mul_0", False)),
            "eps1": repr(float(sem.get("epsilon_1", 0.0))), "wb1": repr(float(sem.get("weight_bias_1", 0.0))),
            "fp32_mul1": bool(sem.get("fp32_scale_mul_1", False)),
        }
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
        extra: dict[str, object] = {"has_norm_out": False}
        if is_add:
            addend, res = raw["inputs"][1]["buffers"][0], out_bufs[2]
            extra.update({
                "addend_ptr": _pointer(addend), "addend_row_stride": addend["abi"]["scalar_storage_strides"][0],
                "res_ptr": _pointer(res), "res_row_stride": res["abi"]["scalar_storage_strides"][0],
            })
        norm_idx = 3 if is_add else 2
        if len(out_bufs) > norm_idx:
            norm_out = out_bufs[norm_idx]
            extra.update({
                "has_norm_out": True,
                "norm_ptr": _pointer(norm_out),
                "norm_row_stride": norm_out["abi"]["scalar_storage_strides"][0],
            })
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


__all__ = [
    "propose_quantize_nvfp4_region",
    "propose_quantize_q8_1_region",
    "quantize_nvfp4_call",
    "quantize_q8_1_call",
    "quantized_weight_parameters",
    "weight_load",
]
