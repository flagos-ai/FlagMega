# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local matmul over explicit packed codes and scale buffers."""

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.compiler.core.codegen.triton.families.bindings.common import register_builtin_family_encoder
from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
    bind_dp4a_schedule,
    bind_gemv_schedule,
    bind_mma_schedule,
    is_portable_variant,
    select_scheduled_implementation,
)
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import (
    _buffer,
    _next_power_of_two,
    _pointer,
    _static_shape,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.compiler.core.codegen.triton.traits.quant_dequant import quant_dequant_trait
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.errors import CodegenError
from flagmega.ir import DType, QuantizedTensorType, logical_type
from flagmega.ir.formats.weight_storage import NVFP4_GLOBAL_SCALE

_TILE_N = 16
_INTEGER_MODES = frozenset({
    "int8_block32", "int16_block32", "ggml_q8_1", "ggml_q8_1_fp32", "ggml_q8_1_ds4",
    "q8_0_rne_f32", "q8_1_rne",
})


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


def _weight_bit_planes(node, context) -> str | None:
    weight = context.module.node_map[node.inputs[1]]
    if not weight.inputs:
        return None
    codes_node = context.module.node_map[weight.inputs[0]]
    bp = codes_node.metadata.get("bit_planes")
    if isinstance(bp, str) and bp:
        return bp
    meta = context.module.metadata
    if meta.get("int8_head_bit_planes") == "dp4a_3_3_2":
        head_key = meta.get("dflash_head_key")
        wkey = codes_node.attrs.get("key") or codes_node.metadata.get("weight_key") or ""
        if head_key and (wkey == f"{head_key}.codes" or wkey.startswith(f"{head_key}.codes.reshard.")):
            return "dp4a_3_3_2"
    return None


def _weight_contract_matches(impl, params, mode, *, encoding: str | None = None, bit_planes: str | None = None) -> bool:
    contract = impl.contract
    weight_encoding = params["encoding"] if encoding is None else encoding
    if contract.get("weight_encoding") != weight_encoding:
        return False
    if contract.get("bit_planes") != bit_planes:
        return False
    if contract.get("activation_encoding") is not None or contract.get("fusion_role") is not None:
        return False
    scheme = contract.get("kernel_scheme")
    allowed_modes = contract.get("allowed_activation_modes")
    if allowed_modes is not None:
        if mode not in allowed_modes or params["global_scale"] != 1.0:
            return False
    elif mode != "none" or (scheme not in ("nvfp4_mma", "nvfp4_gemv") and params["global_scale"] != 1.0):
        return False
    req_scale_block = contract.get("scale_block")
    if req_scale_block is not None:
        if params["scale_block"] != tuple(req_scale_block):
            return False
    elif params["scale_block"] is not None:
        return False
    allowed_dequant = contract.get("allowed_dequant_dtypes")
    if allowed_dequant is not None:
        if params["dequant_dtype"] not in (None, *allowed_dequant):
            return False
    elif params["dequant_dtype"] is not None:
        return False
    return True


def _bind_quantized_rule(impl, rule, tokens, width, k, params, *, lhs_node=None):
    scheme = impl.contract.get("kernel_scheme")
    if scheme == "dp4a":
        return bind_dp4a_schedule(impl, rule, tokens, width, k, params)
    if scheme == "dp4a_q8":
        return bind_dp4a_schedule(impl, rule, tokens, width, k, params, require_full_warps=True)
    if scheme in ("nvfp4_mma", "q8_mma", "q6_k_mma"):
        return bind_mma_schedule(impl, rule, tokens, width, k, params)
    if scheme == "nvfp4_mma_w4a4":
        per_tensor = bool((lhs_node.attrs.get("schedule_hint") or {}).get("per_tensor_scale", False))
        return bind_mma_schedule(
            impl, rule, tokens, width, k, params, extra_params={"has_act_global_scale": per_tensor},
        )
    if scheme == "nvfp4_gemv":
        return bind_gemv_schedule(impl, rule, tokens, width, k, params)
    if scheme == "q8_dp4a3_head":
        return bind_gemv_schedule(impl, rule, tokens, width, k, params)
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
    return None


def _effective_weight_encoding(node, context, params) -> str:
    encoding = params["encoding"]
    if encoding == "block_fp8" and params["scale_block"] == (1, 32):
        weight = context.module.node_map[node.inputs[1]]
        codes_node = context.module.node_map[weight.inputs[0]]
        if logical_type(codes_node.type).dtype == DType.UINT8:
            return "q8_0"
    return encoding


def _select_hardware_variant(node, context, params, mode, candidates):
    hardware = getattr(context.target, "hardware", None)
    if hardware is None:
        return None
    lhs_node = context.module.node_map[node.inputs[0]]
    out = logical_type(node.type)
    tokens, width_dim = out.shape
    width = width_dim.fixed_value
    m_max = tokens.fixed_value if tokens.is_fixed else (tokens.maximum or 1)
    encoding = _effective_weight_encoding(node, context, params)
    if isinstance(lhs_node.type, QuantizedTensorType):
        k = lhs_node.type.shape[-1].fixed_value
        act_enc = lhs_node.type.encoding.name
        problem = ScheduleProblem(
            "matmul", m=m_max, n=width, k=k, dtype=lhs_node.type.logical_dtype,
            weight_encoding=encoding, activation_encoding=act_enc,
        )
        impl, rule = select_scheduled_implementation(
            hardware, candidates, problem,
            predicate=lambda c: (
                c.contract.get("weight_encoding") == encoding
                and c.contract.get("activation_encoding") == act_enc
                and c.contract.get("fusion_role") is None
            ),
            allow_portable=False,
        )
        if impl is None or rule is None:
            return None
        return _bind_quantized_rule(impl, rule, tokens, width, k, params, lhs_node=lhs_node)

    lhs = logical_type(lhs_node.type)
    k = lhs.shape[-1].fixed_value
    bit_planes = _weight_bit_planes(node, context)
    problem = ScheduleProblem("matmul", m=m_max, n=width, k=k, dtype=lhs.dtype, weight_encoding=encoding)
    impl, rule = select_scheduled_implementation(
        hardware, candidates, problem,
        predicate=lambda c: _weight_contract_matches(c, params, mode, encoding=encoding, bit_planes=bit_planes),
    )
    if impl is None or rule is None or is_portable_variant(impl.variant):
        return None
    return _bind_quantized_rule(impl, rule, tokens, width, k, params)


def propose_quantized_matmul(node, context):
    from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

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
        if work is None:
            from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal

            return _proposal((context.configure_implementation(impl, semantic_parameters=variant_params),))
        return propose_ragged(
            node, context, "quantized_matmul", work,
            implementations=(impl,), semantic_parameters=variant_params,
        )
    portable_candidates = tuple(impl for impl in candidates if impl.variant in ("portable", "local")) or candidates
    return propose_ragged(
        node, context, "quantized_matmul", tokens * -(-width.fixed_value // _TILE_N),
        implementations=portable_candidates, semantic_parameters=params,
    )


def _propose_native_matmul(node, context, params, mode):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal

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
        helper = (
            "from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_experts "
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


@register_builtin_family_encoder('quantized_matmul', category='matmul')
def quantized_matmul_call(raw):
    params = raw["parameters"]
    variant = raw["variant"]
    scheme = params.get("kernel_scheme")
    result = _buffer(raw, "outputs", "result")
    _, width = _static_shape(result["abi"], "local_capacity_shape")
    if scheme in ("dp4a_q8", "dp4a_q8_glu"):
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
        if scheme == "dp4a_q8_glu":
            gate_w = raw["inputs"][1]["buffers"][0]
            up_w = raw["inputs"][2]["buffers"][0]
            return {**base, "gate_weight_ptr": _pointer(gate_w), "up_weight_ptr": _pointer(up_w)}
        return {**base, "weight_ptr": _pointer(raw["inputs"][1]["buffers"][0])}
    source = _buffer(raw, "inputs", "lhs")
    _, k = _static_shape(source["abi"], "local_capacity_shape")
    if scheme == "dp4a":
        codes = _buffer(raw, "inputs", "rhs")
        tile = params.get("dp4a_tile_n", params.get("tile_n", 4))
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
    if scheme == "nvfp4_mma_w4a4":
        from flagmega.compiler.ops.quantized.codegen.triton.block_quant_matmul import encode_nvfp4_w4a4_call

        return encode_nvfp4_w4a4_call(raw, params, result, width, _nvfp4_global_scale_expr(raw, params))
    if scheme in ("q6_k_dp4a_m8", "q6_k_int8_mma"):
        from flagmega.compiler.ops.quantized.codegen.triton.block_quant_matmul import encode_q6_k_phased_call

        return encode_q6_k_phased_call(raw, scheme, source, result, width, k)
    if scheme == "q6_k_mma":
        from flagmega.compiler.core.codegen.triton.families.bindings.common import _triton_dtype

        codes = _buffer(raw, "inputs", "rhs")
        bm = params["mma_tile_m"]
        bn = params["mma_tile_n"]
        bk = params["mma_tile_k"]
        num_stages = params.get("mma_num_stages", 2)
        return {
            "width": width, "k": k, "tile_m": bm, "tile_n": bn, "tile_k": bk,
            "tiles_n": -(-width // bn),
            "num_stages": num_stages,
            "tokens": emit_active_extent(result["abi"], 0),
            "source_ptr": _pointer(source),
            "source_row_stride": source["abi"]["scalar_storage_strides"][0],
            "weight_ptr": _pointer(codes),
            "output_ptr": _pointer(result),
            "output_row_stride": result["abi"]["scalar_storage_strides"][0],
            "output_dtype": _triton_dtype(str(result["abi"]["scalar_dtype"])),
        }
    if scheme == "q8_mma":
        from flagmega.compiler.core.codegen.triton.families.bindings.common import _triton_dtype

        codes = _buffer(raw, "inputs", "rhs")
        scales = _buffer(raw, "inputs", "rhs", 1)
        bm = params["mma_tile_m"]
        bn = params["mma_tile_n"]
        bk = params["mma_tile_k"]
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
            "output_dtype": _triton_dtype(str(result["abi"]["scalar_dtype"])),
        }
    if scheme == "nvfp4_mma":
        codes = _buffer(raw, "inputs", "rhs")
        scales = _buffer(raw, "inputs", "rhs", 1)
        bm = params["mma_tile_m"]
        bn = params["mma_tile_n"]
        bk = params["mma_tile_k"]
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
    if scheme == "q8_dp4a3_head":
        from flagmega.compiler.core.codegen.triton.families.bindings.common import _triton_dtype

        codes = _buffer(raw, "inputs", "rhs")
        scales = _buffer(raw, "inputs", "rhs", 1)
        return {
            "width": width, "k": k, "tile": 8, "tiles": -(-width // 8),
            "tokens": emit_active_extent(result["abi"], 0),
            "source_ptr": _pointer(source),
            "source_row_stride": source["abi"]["scalar_storage_strides"][0],
            "weight_ptr": _pointer(codes),
            "scale_ptr": _pointer(scales),
            "output_ptr": _pointer(result),
            "output_row_stride": result["abi"]["scalar_storage_strides"][0],
            "output_dtype": _triton_dtype(str(result["abi"]["scalar_dtype"])),
        }
    if scheme == "nvfp4_gemv":
        codes = _buffer(raw, "inputs", "rhs")
        scales = _buffer(raw, "inputs", "rhs", 1)
        tile = params["gemv_tile_n"]
        tile_k = params["gemv_tile_k"]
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


from flagmega.compiler.core.codegen.triton.families.selection.workspaces import (  # noqa: E402
    register_workspace_calculator,
)


@register_workspace_calculator("quantized_matmul")
def _reserve_quantized_matmul_workspaces(*, variant, module, node, workspace, **_):
    from flagmega.ir import DType
    from flagmega.ir.types.distributed_inference import tensor_of

    if variant == "sm120_q6_k_dp4a":
        lhs = tensor_of(module.node_map[node.inputs[0]].type)
        m_max = lhs.shape[0].fixed_value if lhs.shape[0].is_fixed else (lhs.shape[0].maximum or 1)
        k = lhs.shape[-1].fixed_value
        groups = -(-m_max // 8)
        workspace("q8_codes", DType.INT32, (groups * 2 * k,), 128)
        workspace("q8_scales", DType.FLOAT16, (groups * (k // 4),), 128)
    elif variant == "sm120_q6_k_int8_mma":
        lhs = tensor_of(module.node_map[node.inputs[0]].type)
        out = tensor_of(node.type)
        k = lhs.shape[-1].fixed_value
        n = out.shape[-1].fixed_value
        workspace("dense_value", DType.UINT8, (lhs.shape[0], k * 2), 128)
        workspace("dense_weight", DType.UINT8, (n, k * 2), 128)
