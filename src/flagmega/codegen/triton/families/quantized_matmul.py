# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local matmul over explicit packed codes and scale buffers."""

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.layout.operand_bindings import _buffer, _next_power_of_two, _pointer, _static_shape
from flagmega.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.codegen.triton.traits.quant_dequant import quant_dequant_trait
from flagmega.errors import CodegenError
from flagmega.ir import logical_type
from flagmega.ir.formats.weight_storage import NVFP4_GLOBAL_SCALE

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
    return propose_ragged(
        node, context, "quantized_matmul", tokens * -(-width.fixed_value // _TILE_N),
        implementations=candidates, semantic_parameters=params,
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


def quantized_matmul_call(raw):
    source = _buffer(raw, "inputs", "lhs")
    result = _buffer(raw, "outputs", "result")
    _, k = _static_shape(source["abi"], "local_capacity_shape")
    _, width = _static_shape(result["abi"], "local_capacity_shape")
    params = raw["parameters"]
    tile = params["tile_n"]
    mode = raw["semantic_attrs"].get("activation_quantization", "none")
    step = 32 if mode in _INTEGER_MODES else (
        (params["scale_block"] or (1, params["block_elements"]))[1] if mode == "dynamic_fp8" else min(k, 128)
    )
    if raw["variant"] == "cpu_native":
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
