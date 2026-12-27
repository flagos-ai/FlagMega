# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local matmul over explicit packed codes and scale buffers."""

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.layout.operand_bindings import _buffer, _next_power_of_two, _pointer, _static_shape
from flagmega.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.codegen.triton.traits.quant_dequant import quant_dequant_trait
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.contracts.schedule_tuning import lookup_schedule_rule
from flagmega.errors import CodegenError
from flagmega.ir import DType, logical_type
from flagmega.ir.formats.weight_storage import NVFP4_GLOBAL_SCALE
from flagmega.ir.types.dim_expr import ceil_div

_TILE_N = 16
_INTEGER_MODES = frozenset({
    "int8_block32", "int16_block32", "ggml_q8_1", "ggml_q8_1_fp32", "ggml_q8_1_ds4",
    "q8_0_rne_f32", "q8_1_rne",
})


def implementation():
    return TritonImplementation(
        "tir.quantized_matmul.local", "quantized_matmul", "local", {"tile_n": _TILE_N},
        contract={"standalone_tasks": True},
        facts={"required_codegen_backend": "triton"},
    )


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
    }


def _legal_hardware_variants(by_variant, hardware, params, mode, lhs, k):
    encoding = params["encoding"]
    legal: list[str] = []
    if (
        "nvidia_dp4a" in by_variant
        and hardware.supports("dp4a")
        and encoding == "iq4_xs"
        and params["scale_block"] is None
        and params["dequant_dtype"] is None
        and params["global_scale"] == 1.0
        and mode in ("none", "ggml_q8_1", "q8_1_rne")
        and lhs.dtype in (DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32)
        and k % 256 == 0
    ):
        legal.append("nvidia_dp4a")
    if (
        encoding == "nvfp4"
        and params["scale_block"] == (1, 16)
        and params["dequant_dtype"] in (None, "bfloat16")
        and mode == "none"
        and hardware.supports("fp4_mma")
    ):
        if "sm120_nvfp4_mma" in by_variant and k % 64 == 0:
            legal.append("sm120_nvfp4_mma")
        if "sm120_nvfp4_gemv" in by_variant and k % 16 == 0:
            legal.append("sm120_nvfp4_gemv")
    if "local" in by_variant:
        legal.append("local")
    return legal


def _select_hardware_variant(node, context, params, mode, candidates):
    hardware = getattr(context.target, "hardware", None)
    if hardware is None:
        return None
    by_variant = {impl.variant: impl for impl in candidates}
    lhs = logical_type(context.module.node_map[node.inputs[0]].type)
    out = logical_type(node.type)
    tokens, width_dim = out.shape
    k = lhs.shape[-1].fixed_value
    width = width_dim.fixed_value
    m_max = tokens.fixed_value if tokens.is_fixed else (tokens.maximum or 1)
    encoding = params["encoding"]

    legal = _legal_hardware_variants(by_variant, hardware, params, mode, lhs, k)
    if not legal:
        return None

    rule = lookup_schedule_rule(
        hardware,
        ScheduleProblem("matmul", m=m_max, n=width, k=k, dtype=lhs.dtype, weight_encoding=encoding),
        allowed_variants=legal,
    )
    if rule is None or rule.variant in (None, "local"):
        return None

    chosen = rule.variant
    if chosen == "nvidia_dp4a":
        req_tile = rule.candidate.tile_n
        tile_n = next((t for t in (req_tile, 8, 4, 2, 1) if width % t == 0 and t <= req_tile), None)
        num_warps = rule.candidate.num_warps
        if tile_n is not None and (tile_n >= num_warps or k % (512 * (num_warps // tile_n)) == 0):
            dp4a_params = {
                **params,
                "dp4a_tile_n": tile_n,
                "dp4a_num_warps": num_warps,
                "compute_num_warps": num_warps,
            }
            if rule.candidate.maxnreg is not None:
                dp4a_params["maxnreg"] = rule.candidate.maxnreg
            if (sched := rule.extra_param("dp4a_schedule")) is not None:
                dp4a_params["dp4a_schedule"] = sched
            if (simt_order := rule.extra_param("simt_k128_order")) is not None:
                dp4a_params["simt_k128_order"] = bool(simt_order)
            if (exact_div := rule.extra_param("exact_div")) is not None:
                dp4a_params["exact_div"] = bool(exact_div)
            return by_variant["nvidia_dp4a"], tokens * (width // tile_n), dp4a_params

    if chosen == "sm120_nvfp4_mma":
        bm, bn, bk = rule.candidate.tile_m, rule.candidate.tile_n, rule.candidate.tile_k
        warps = rule.candidate.num_warps
        stages = rule.candidate.num_stages
        if k % bk == 0:
            work = ceil_div(tokens, bm) * -(-width // bn)
            return (
                by_variant["sm120_nvfp4_mma"],
                work,
                {
                    **params,
                    "mma_tile_m": bm,
                    "mma_tile_n": bn,
                    "mma_tile_k": bk,
                    "compute_num_warps": warps,
                    "mma_num_stages": stages,
                },
            )

    if chosen == "sm120_nvfp4_gemv":
        tile_n = rule.candidate.tile_n
        tile_k = min(256, rule.candidate.tile_k)
        if k % tile_k != 0:
            tile_k = 64 if k % 64 == 0 else 16
        work = tokens * -(-width // tile_n)
        return (
            by_variant["sm120_nvfp4_gemv"],
            work,
            {
                **params,
                "gemv_tile_n": tile_n,
                "gemv_tile_k": tile_k,
                "compute_num_warps": rule.candidate.num_warps,
            },
        )
    return None


def propose_quantized_matmul(node, context):
    from flagmega.codegen.triton.candidates.core import propose_ragged

    if node.attrs["transpose_a"] or not node.attrs["transpose_b"]:
        raise CodegenError("Quantized matmul requires row-major transposed weights.", node_id=node.id)
    weight = context.module.node_map[node.inputs[1]]
    if weight.type.layout.kind != "row_major":
        raise CodegenError("Quantized matmul requires row-major weights.", node_id=node.id)
    params = quantized_weight_parameters(weight)
    mode = node.attrs.get("activation_quantization", "none")
    if mode not in _INTEGER_MODES | {"none", "fp16_operands", "fp16_hmx", "dynamic_fp8"}:
        raise CodegenError(f"Unsupported quantized matmul activation rounding {mode!r}.", node_id=node.id)
    tokens, width = logical_type(node.type).shape
    candidates = context.implementations("quantized_matmul", node=node)
    params["vector_schedule"] = configured_vector_schedule(
        vectorization_contract(node), lowering="output_tile", tile_n=_TILE_N)
    if context.codegen_backend == "cpp":
        return _propose_native_matmul(node, context, params, mode)
    selected = _select_hardware_variant(node, context, params, mode, candidates)
    if selected is not None:
        impl, work, variant_params = selected
        return propose_ragged(
            node, context, "quantized_matmul", work,
            implementations=(impl,), semantic_parameters=variant_params,
        )
    local_candidates = tuple(impl for impl in candidates if impl.variant == "local") or candidates
    return propose_ragged(
        node, context, "quantized_matmul", tokens * -(-width.fixed_value // _TILE_N),
        implementations=local_candidates, semantic_parameters=params,
    )


def _propose_native_matmul(node, context, params, mode):
    from flagmega.codegen.triton.candidates.core import _proposal

    native = context.implementation_model.implementation("tir.quantized_matmul.cpu_native")
    if (native is None or params["scale_block"] is not None
            or mode not in native.contract.get("activation_modes", ("none",))
            or params["encoding"] not in {"iq4_xs", "q4_k", "q4_0", "q4_1", "q5_0", "q5_k", "q6_k", "q8_0"}):
        raise CodegenError("C++ has no native packed matmul for this operand contract.", node_id=node.id)
    return _proposal((context.configure_implementation(native, semantic_parameters=params),))


def _address(buffer, coordinates):
    return f"{_pointer(buffer)} + ({emit_local_scalar_offset(buffer['abi'], coordinates)})"


def weight_load(raw, formal, width, k, *, expert=None):
    params = raw["parameters"]
    codes = _buffer(raw, "inputs", formal)
    rows = ("_fm_col[:, None]", "_fm_k[None, :]")
    dims = rows if expert is None else (expert, *rows)
    scale_block = params["scale_block"]
    encoding = params["encoding"]
    if scale_block is None:
        try:
            trait = quant_dequant_trait(encoding)
        except KeyError as error:
            raise CodegenError(f"No Triton dequantization trait for {encoding!r}.") from error
        row = rows[0] if expert is None else f"({expert} * {width} + {rows[0]})"
        return trait.load(_pointer(codes), row, rows[1], "_fm_live", k), "\n".join((*trait.imports, trait.definition()))

    block_n, block_k = scale_block
    scales = _buffer(raw, "inputs", formal, 1)
    scale_dims = (*dims[:-2], f"({rows[0]} // {block_n})", f"({rows[1]} // {block_k})")
    scale = f"tl.load({_address(scales, scale_dims)}, _fm_live, 0)"
    if encoding == "nvfp4":
        ptr = _address(codes, (*dims[:-1], f"({rows[1]} // 2)"))
        byte = f"tl.load({ptr}, _fm_live, 0).to(tl.int32)"
        code = f"(({byte} >> (4 * ({rows[1]} % 2))) & 15)"
        helper = "from flagmega.codegen.triton.kernels._shared.jit.portable.routed_experts import decode_e2m1"
        decoded = f"decode_e2m1({code}) * {scale}.to(tl.float8e4nv, bitcast=True).to(tl.float32)"
        if params["tensor_scale"]:
            global_scale = _buffer(raw, "inputs", formal, 2)
            coordinate = ("0", "0") if expert is None else (expert, "0", "0")
            decoded = f"({decoded}) * tl.load({_address(global_scale, coordinate)})"
        else:
            decoded = f"({decoded}) * {NVFP4_GLOBAL_SCALE!r}"
    else:
        value = f"tl.load({_address(codes, dims)}, _fm_live, 0)"
        dtype = codes["abi"]["scalar_dtype"]
        if dtype == "uint8":
            value += ".to(tl.int8, bitcast=True)"
        decoded, helper = f"{value}.to(tl.float32) * {scale}.to(tl.float32)", ""
    if dtype := params["dequant_dtype"]:
        dtype = {"bfloat16": "tl.bfloat16", "float16": "tl.float16", "float32": "tl.float32"}[dtype]
        decoded = f"({decoded}).to({dtype}).to(tl.float32)"
    return f"({decoded}) * {params['global_scale']!r}", helper


def _nvfp4_global_scale_expr(raw, params):
    base = f"{params['global_scale']!r}"
    if params["tensor_scale"]:
        global_scale = _buffer(raw, "inputs", "rhs", 2)
        return f"(tl.load({_address(global_scale, ('0', '0'))}).to(tl.float32) * {base})"
    return f"({NVFP4_GLOBAL_SCALE!r} * {base})"


def quantized_matmul_call(raw):
    params = raw["parameters"]
    variant = raw["variant"]
    result = _buffer(raw, "outputs", "result")
    _, width = _static_shape(result["abi"], "local_capacity_shape")
    if variant in ("nvidia_dp4a_q8", "nvidia_dp4a_q8_glu"):
        packed = raw["inputs"][0]["buffers"][0]
        scales = raw["inputs"][0]["buffers"][1]
        _, k = _static_shape(packed["abi"], "local_capacity_shape")
        tile = params.get("dp4a_tile_n", params.get("tile_n", 4))
        num_warps = params.get("dp4a_num_warps", 4)
        base = {
            "width": width, "k": k, "tile": tile, "tiles": width // tile,
            "tokens": emit_active_extent(result["abi"], 0),
            "num_warps": num_warps, "weight_alignment": 8,
            "simt_k128_order": bool(params.get("simt_k128_order", k <= 6144)),
            "packed_ptr": f"({_pointer(packed)}).to(tl.pointer_type(tl.uint32))",
            "packed_row_stride": packed["abi"]["scalar_storage_strides"][0] // 4,
            "scales_ptr": _pointer(scales),
            "scales_row_stride": scales["abi"]["scalar_storage_strides"][0],
            "weight_row_bytes": (k // 256) * 136,
            "output_ptr": _pointer(result),
            "output_row_stride": result["abi"]["scalar_storage_strides"][0],
        }
        if variant == "nvidia_dp4a_q8_glu":
            gate_w = raw["inputs"][1]["buffers"][0]
            up_w = raw["inputs"][2]["buffers"][0]
            return {**base, "gate_weight_ptr": _pointer(gate_w), "up_weight_ptr": _pointer(up_w)}
        return {**base, "weight_ptr": _pointer(raw["inputs"][1]["buffers"][0])}
    source = _buffer(raw, "inputs", "lhs")
    _, k = _static_shape(source["abi"], "local_capacity_shape")
    if variant == "nvidia_dp4a":
        codes = _buffer(raw, "inputs", "rhs")
        tile = params.get("dp4a_tile_n", params["tile_n"])
        num_warps = params.get("dp4a_num_warps", 4)
        default_sched = "pipelined_cs" if (k % 512 == 0 and k <= 6144) else "v3"
        schedule = params.get("dp4a_schedule", default_sched)
        if schedule in ("pipelined_cs", "pipelined_nc") and k % 512 != 0:
            schedule = "v3"
        simt_k128_order = bool(params.get("simt_k128_order", True))
        if schedule in ("pipelined_cs", "pipelined_nc"):
            simt_k128_order = True
        exact_div = bool(params.get("exact_div", True))
        return {
            "width": width, "k": k, "tile": tile, "tiles": width // tile,
            "tokens": emit_active_extent(result["abi"], 0),
            "num_warps": num_warps, "weight_alignment": 8,
            "wide_source": source["abi"]["scalar_dtype"] == "float32",
            "schedule": schedule,
            "simt_k128_order": simt_k128_order,
            "exact_div": exact_div,
            "source_ptr": _pointer(source),
            "source_row_stride": source["abi"]["scalar_storage_strides"][0],
            "weight_ptr": _pointer(codes),
            "weight_row_bytes": (k // 256) * 136,
            "output_ptr": _pointer(result),
            "output_row_stride": result["abi"]["scalar_storage_strides"][0],
        }
    if variant == "sm120_nvfp4_mma_w4a4":
        from flagmega.codegen.triton.renderers.common import _triton_dtype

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
        bm = params.get("mma_tile_m", params["tile_m"])
        bn = params.get("mma_tile_n", params["tile_n"])
        bk = params.get("mma_tile_k", params["tile_k"])
        num_stages = params.get("mma_num_stages", 3)
        unmasked = (
            not result["abi"].get("active_shape_data")
            and rows % bm == 0
            and width % bn == 0
        )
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
            "tiles_n": -(-width // bn),
            "mma_warps_m": wm,
            "mma_warps_n": wn,
            "num_stages": num_stages,
            "unmasked": unmasked,
            "tokens": emit_active_extent(result["abi"], 0),
            "a_codes_ptr": _pointer(a_codes),
            "a_scales_ptr": _pointer(a_scales),
            "weight_ptr": _pointer(codes),
            "scale_ptr": _pointer(scales),
            "output_ptr": _pointer(result),
            "output_row_stride": result["abi"]["scalar_storage_strides"][0],
            "output_dtype": _triton_dtype(str(result["abi"]["scalar_dtype"])),
            "weight_global_scale": _nvfp4_global_scale_expr(raw, params),
            "act_global_scale": act_global_scale,
        }
    if variant == "sm120_nvfp4_mma":
        codes = _buffer(raw, "inputs", "rhs")
        scales = _buffer(raw, "inputs", "rhs", 1)
        bm = params.get("mma_tile_m", params["tile_m"])
        bn = params.get("mma_tile_n", params["tile_n"])
        bk = params.get("mma_tile_k", params["tile_k"])
        num_stages = params.get("mma_num_stages", 2)
        return {
            "width": width, "k": k, "tile_m": bm, "tile_n": bn, "tile_k": bk,
            "tiles_n": -(-width // bn),
            "num_stages": num_stages,
            "tokens": emit_active_extent(result["abi"], 0),
            "source_ptr": _pointer(source),
            "source_row_stride": source["abi"]["scalar_storage_strides"][0],
            "weight_ptr": _pointer(codes),
            "scale_ptr": _pointer(scales),
            "output_ptr": _pointer(result),
            "output_row_stride": result["abi"]["scalar_storage_strides"][0],
            "weight_global_scale": _nvfp4_global_scale_expr(raw, params),
        }
    if variant == "sm120_nvfp4_gemv":
        codes = _buffer(raw, "inputs", "rhs")
        scales = _buffer(raw, "inputs", "rhs", 1)
        tile = params.get("gemv_tile_n", params["tile_n"])
        tile_k = params.get("gemv_tile_k", params["tile_k"])
        return {
            "width": width, "k": k, "tile": tile, "tiles": -(-width // tile), "tile_k": tile_k,
            "tokens": emit_active_extent(result["abi"], 0),
            "source_ptr": _pointer(source),
            "source_row_stride": source["abi"]["scalar_storage_strides"][0],
            "weight_ptr": _pointer(codes),
            "scale_ptr": _pointer(scales),
            "output_ptr": _pointer(result),
            "output_row_stride": result["abi"]["scalar_storage_strides"][0],
            "weight_global_scale": _nvfp4_global_scale_expr(raw, params),
        }
    tile = params["tile_n"]
    mode = raw["semantic_attrs"].get("activation_quantization", "none")
    step = 32 if mode in _INTEGER_MODES else (
        (params["scale_block"] or (1, params["block_elements"]))[1] if mode == "dynamic_fp8" else min(k, 128)
    )
    if variant == "cpu_native":
        codes = _buffer(raw, "inputs", "rhs")
        return {
            "width": width, "k": k, "tokens": _static_shape(result["abi"], "local_capacity_shape")[0],
            "encoding": params["encoding"].upper(), "mode": mode, "weight": _address(codes, ("column", "0")),
            "source": _address(source, ("token", "0")), "output": _address(result, ("token", "column")),
        }
    load, helper = weight_load(raw, "rhs", width, k)
    return {
        "width": width, "k": k, "tile": tile, "tiles": -(-width // tile),
        "tokens": emit_active_extent(result["abi"], 0),
        "step_k": step, "tile_k": _next_power_of_two(step), "mode": mode,
        "uses_fp16_operands": mode in ("fp16_operands", "fp16_hmx"),
        "source": _address(source, ("_fm_token", "_fm_k")), "weight_load": load, "quant_helper": helper,
        "output": _address(result, ("_fm_token", "_fm_col")),
    }


def quantize_nvfp4_call(raw):
    source = _buffer(raw, "inputs", "value")
    codes = _buffer(raw, "outputs", "result_0")
    scales = _buffer(raw, "outputs", "result_1")
    params = raw["parameters"]
    per_tensor_scale = bool(params.get("per_tensor_scale", False))
    ag_ptr = _pointer(_buffer(raw, "outputs", "result_2")) if per_tensor_scale else None
    rows, src_k = _static_shape(source["abi"], "local_capacity_shape")
    sem = raw.get("semantic_attrs", {})
    swiglu = bool(sem.get("swiglu", False))
    k = src_k // 2 if swiglu else src_k
    gate_first = bool(sem.get("gate_first", True))
    rows_per_cta = int(params.get("rows_per_cta", 8))
    groups_per_tile = int(params.get("groups_per_tile", 32))
    groups_k = k // 16
    unmasked = (
        not source["abi"].get("active_shape_data")
        and rows % rows_per_cta == 0
        and groups_k % groups_per_tile == 0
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


def quantize_q8_1_call(raw):
    params = raw["parameters"]
    packed, scales = _buffer(raw, "outputs", "result_0"), _buffer(raw, "outputs", "result_1")
    is_norm = raw["variant"] in ("sm120_rms_norm_q8", "sm120_add_rms_norm_q8")
    source = raw["inputs"][0]["buffers"][0] if is_norm else _buffer(raw, "inputs", "value")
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
        is_add = raw["variant"] == "sm120_add_rms_norm_q8"
        extra = {}
        if is_add:
            addend, res = raw["inputs"][1]["buffers"][0], _buffer(raw, "outputs", "result_2")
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
        "tiles_k": -(-(k // 32) // groups_per_cta),
        "wide_source": source["abi"]["scalar_dtype"] == "float32",
    }
