# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense one-owner ABI bindings for grouped stream mixing."""

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _logical_dimensions,
    _parameter,
    _pointer,
    _static_shape,
    dense_row_abi,
    dense_token_abi,
)
from flagmega.codegen.triton.renderers.residual.hc_pre_mix import _norm_weight_stride as _norm_weight_stride
from flagmega.codegen.triton.renderers.residual.hc_pre_mix import _sm120_hc8_pre_mix_call as _sm120_hc8_pre_mix_call
from flagmega.codegen.triton.renderers.residual.hc_pre_mix import (
    _sm120_hc8_up_collapse_call as _sm120_hc8_up_collapse_call,
)
from flagmega.codegen.triton.renderers.residual.hc_pre_mix import expand_hc8_pre_mix as expand_hc8_pre_mix
from flagmega.errors import CodegenError
from flagmega.ir import tensor_type
from flagmega.ir.ops.nn.moe.routed_experts import ROUTED_ACC_SCALE


def _is_dynamic_task(raw):
    mapping = raw.get("parameters", {}).get("task_mapping")
    return isinstance(mapping, Mapping) and "work_size" in mapping


def _task_loop(raw):
    return {"cpp_task_mapping": "independent-cta"} if _is_dynamic_task(raw) else {}


def _is_chip_shared(*bindings):
    return all(
        b["abi"].get("memory_sharing_scope") != "block"
        and str(b["abi"].get("storage_kind")) in {"canonical_global", "compact_per_chip"}
        for b in bindings
    )


def hc_pre_norm_call(raw):
    if raw["variant"] == "norm_down_gate":
        return _hc_pre_norm_call(raw)
    if raw["variant"] == "inject_norm_rows":
        return _hc_inject_norm_rows_call(raw)
    attrs = raw["semantic_attrs"]
    streams = _buffer(raw, "inputs", "streams")
    weight = _buffer(raw, "inputs", "norm_weight")
    stream_dtype = streams["abi"]["scalar_dtype"]
    if stream_dtype not in ("float32", "bfloat16"):
        raise CodegenError("HcPreNorm requires FP32 or BF16 streams.")
    tokens, *features = dense_token_abi(streams["abi"], stream_dtype)
    packed = prod(features)
    width = packed // attrs["hc_count"]
    packed_index = raw["parameters"].get("hc8_packed_output")
    residual = bool(_parameter(raw, "inputs", "residual")["buffers"])
    name = f"result_{int(residual)}" if residual or packed_index is not None else "result"
    result = _buffer(raw, "outputs", name)
    inv_rms = attrs.get("emit_inv_rms", False)
    result_dtype = "float32" if inv_rms else attrs["output_dtype"]
    result_width = attrs["hc_count"] if inv_rms else packed
    if dense_token_abi(result["abi"], result_dtype) != (tokens, result_width):
        raise CodegenError("HcPreNorm result differs from its normalization output geometry.")
    optional = {}
    if residual:
        delta = _buffer(raw, "inputs", "residual")
        updated = _buffer(raw, "outputs", "result_0")
        injection = next((item["buffers"] for item in raw["inputs"] if item["formal"] == "injection"), ())
        if injection:
            inj = _buffer(raw, "inputs", "injection")
            # Materialization flattens variadic operands into numbered formals.
            injection_formals = {item["formal"] for item in raw["inputs"]}
            has_routed = bool(injection_formals & {"injection_1", "injection_2"})
            delta_dtype = delta["abi"]["scalar_dtype"] if has_routed else "float32"
            if (dense_token_abi(updated["abi"], stream_dtype) != (tokens, *features)
                    or dense_token_abi(delta["abi"], delta_dtype) != (tokens, width)
                    or dense_token_abi(inj["abi"], "float32") != (tokens, attrs["hc_count"])):
                raise CodegenError("HcPreNorm hyper-injection requires dense FP32 value and injection rows.")
            optional = {"residual": _pointer(delta), "updated": _pointer(updated), "injection": _pointer(inj)}
            if has_routed:
                logit = _buffer(raw, "inputs", "injection_1")
                routed = _buffer(raw, "inputs", "injection_2")
                if dense_token_abi(logit["abi"], "float32") != (tokens, 1):
                    raise CodegenError("HcPreNorm requires dense shared logits.")
                optional.update(shared_logit=_pointer(logit), routed=_pointer(routed))
                optional.update(_norm_routed_arguments(raw, routed, tokens, width, injection_formals))
        else:
            if any(dense_token_abi(binding["abi"], stream_dtype) != (tokens, *features)
                   for binding in (delta, updated)):
                raise CodegenError("HcPreNorm requires full residual and updated stream rows.")
            optional = {"residual": _pointer(delta), "updated": _pointer(updated)}
    chip_shared = _is_chip_shared(result, updated) if residual else _is_chip_shared(result)
    if packed_index is not None:
        quant = _buffer(raw, "outputs", f"result_{packed_index}")
        if (attrs["hc_count"] != 4 or width != 2048 or not _is_dynamic_task(raw)
                or dense_token_abi(quant["abi"], "uint8") != (tokens, packed + 16)):
            raise CodegenError("Packed HC normalization requires four dense streams of width 2048.")
        optional["packed_output"] = _pointer(quant)
    route_pair = raw["parameters"].get("hc_pre_route_pair", False)
    if route_pair and (stream_dtype != "bfloat16" or attrs["hc_count"] != 4 or width != 2048
                       or optional.get("routes") != 8 or not optional["routed_zero_start"]
                       or not _is_dynamic_task(raw)):
        raise CodegenError("Paired HC normalization requires dynamic BF16 streams and eight BF16 route parts.")
    return {
        **attrs, **optional, "streams": _pointer(streams), "weight": _pointer(weight), "result": _pointer(result),
        "tokens": tokens, "packed": packed, "width": width, "stream_bf16": stream_dtype == "bfloat16",
        "block_width": 1 << (width - 1).bit_length(), "dynamic_grid": _is_dynamic_task(raw),
        "chip_shared": chip_shared,
        "route_pair": route_pair,
        "weight_stride": _norm_weight_stride(weight, tokens, packed),
        "tile": raw["parameters"]["elements_per_program"],
        **_task_loop(raw),
    }


def hc_pre_down_gate_call(raw):
    attrs = raw["semantic_attrs"]
    down = _buffer(raw, "inputs", "down")
    tokens, rank = dense_token_abi(down["abi"], "float32")
    head = attrs["up_rank"]
    has_injection = rank > head
    packed_index = raw["parameters"].get("hc8_packed_output")
    up = _buffer(raw, "outputs", "result_0" if has_injection or packed_index is not None else "result")
    if dense_token_abi(up["abi"], "float32") != (tokens, head):
        raise CodegenError("HcPreDownGate requires a dense head output.")
    optional = {}
    if has_injection:
        inject = _buffer(raw, "outputs", "result_1")
        if dense_token_abi(inject["abi"], "float32") != (tokens, rank - head):
            raise CodegenError("HcPreDownGate requires a dense injection output.")
        optional["inject"] = _pointer(inject)
    chip_shared = _is_chip_shared(up, inject) if has_injection else _is_chip_shared(up)
    if packed_index is not None:
        quant = _buffer(raw, "outputs", f"result_{packed_index}")
        if (head != 256 or not _is_dynamic_task(raw)
                or dense_token_abi(quant["abi"], "uint8") != (tokens, head + head // 8)):
            raise CodegenError("Packed HC down gate requires contiguous 256-element head rows.")
        optional["packed_output"] = _pointer(quant)
    return {
        **attrs, **optional, "down": _pointer(down), "result": _pointer(up), "tokens": tokens, "rank": rank,
        "chip_shared": chip_shared,
        "tile": raw["parameters"]["elements_per_program"], "dynamic_grid": _is_dynamic_task(raw), **_task_loop(raw),
    }


def hc_pre_collapse_call(raw):
    if raw["variant"] == "up_collapse":
        return _hc_pre_collapse_call(raw)
    if raw["variant"] == "q4_wmma":
        return _hc_up_collapse_rows_call(raw)
    if raw["variant"] == "sm120_hc8_up_collapse":
        if raw["parameters"].get("hc8_pre_mix_rows"):
            return _sm120_hc8_pre_mix_call(raw)
        return _sm120_hc8_up_collapse_call(raw)
    attrs = raw["semantic_attrs"]
    norm = _buffer(raw, "inputs", "norm_x")
    up = _buffer(raw, "inputs", "up")
    q8 = raw["parameters"].get("q8_1_epilogue", False)
    result = _buffer(raw, "outputs", "result_0" if q8 else "result")
    norm_dtype = norm["abi"]["scalar_dtype"]
    if norm_dtype not in ("float32", "bfloat16"):
        raise CodegenError("HcPreCollapse requires FP32 or BF16 norm_x.")
    tokens, packed = dense_token_abi(norm["abi"], norm_dtype)
    width = packed // attrs["hc_count"]
    tile = raw["parameters"]["elements_per_program"]
    if (dense_token_abi(up["abi"], "float32") != (tokens, packed)
            or dense_token_abi(result["abi"], "float32") != (tokens, width)):
        raise CodegenError("HcPreCollapse requires matched dense stream and output rows.")
    optional = {}
    if q8:
        quant = _buffer(raw, "outputs", "result_1")
        if (width % tile or tile % 32
                or dense_token_abi(quant["abi"], "uint8") != (tokens, width // 32 * 36)
                or quant["abi"]["alignment_bytes"] % 4):
            raise CodegenError("HcPreCollapse Q8_1 requires whole tiles and a dense aligned packed result.")
        optional["q8_result"] = _pointer(quant)
    return {
        **attrs, **optional, "norm": _pointer(norm), "up": _pointer(up), "result": _pointer(result),
        "tokens": tokens, "packed": packed, "width": width, "tile": tile,
        "chip_shared": _is_chip_shared(result),
        "tiles_per_token": (width + tile - 1) // tile, "dynamic_grid": _is_dynamic_task(raw), **_task_loop(raw),
    }


def _dense_affine(abi, packed):
    """One packed row of normalization weights, in any shape that keeps it contiguous."""
    shape = _static_shape(abi, "logical_shape")
    return (prod(shape) == packed and _static_shape(abi, "local_capacity_shape") == shape
            and tuple(abi["scalar_storage_strides"]) == tuple(prod(shape[i + 1:]) for i in range(len(shape)))
            and abi["scalar_dtype"] in ("float32", "bfloat16"))


def _hc_inject_norm_rows_call(raw):
    """Whole dense rows of a prefill chunk; one ordinary CTA per (token, stream)."""
    attrs = raw["semantic_attrs"]
    inject = bool(_parameter(raw, "inputs", "value")["buffers"])
    names = [*(("updated",) if inject else ()), "half_norm", "inverse"]
    outputs = {name: _buffer(raw, "outputs", f"result_{index}") for index, name in enumerate(names)}
    inputs = {name: _buffer(raw, "inputs", name)
              for name in ("streams", "norm_weight", *(("value", "injection") if inject else ()))}
    tokens, packed = dense_row_abi(inputs["streams"]["abi"], "float32")
    width = packed // 4
    expected = {"updated": ("float32", packed), "half_norm": ("float16", packed), "inverse": ("float32", 4),
                "value": ("float32", width), "injection": ("float32", 4)}
    if (attrs["hc_count"] != 4 or width % 256 or not _is_dynamic_task(raw)
            or not _dense_affine(inputs["norm_weight"]["abi"], packed)
            or any(dense_row_abi(item["abi"], expected[name][0]) != (tokens, expected[name][1])
                   for name, item in (*inputs.items(), *outputs.items()) if name in expected)):
        raise CodegenError("HC injection and norm over rows needs dense chunk rows.")
    return {**{name: _pointer(item) for name, item in (*inputs.items(), *outputs.items())},
            "tokens": tokens, "packed": packed, "width": width, "epsilon": attrs["epsilon"],
            "weight_bias": attrs["weight_bias"], **_task_loop(raw)}


def _hc_up_collapse_rows_call(raw):
    """Whole dense rows of a prefill chunk; one ordinary CTA per 64 x 64 result tile."""
    attrs = raw["semantic_attrs"]
    streams, inverse, affine, head, weight = (
        _buffer(raw, "inputs", name) for name in ("streams", "inverse", "norm_weight", "head", "up_weight"))
    result = _buffer(raw, "outputs", "result")
    tokens, packed = dense_row_abi(streams["abi"], "float32")
    rank = _static_shape(head["abi"], "logical_shape")[1]
    width, row_bytes = packed // 4, rank // 256 * 144
    if (attrs["hc_count"] != 4 or width % 64 or rank % 256 or not _is_dynamic_task(raw)
            or dense_row_abi(head["abi"], head["abi"]["scalar_dtype"]) != (tokens, rank)
            or dense_row_abi(weight["abi"], "uint8") != (packed, row_bytes)
            or dense_row_abi(inverse["abi"], "float32") != (tokens, 4) or not _dense_affine(affine["abi"], packed)
            or dense_row_abi(result["abi"], "float32") != (tokens, width)):
        raise CodegenError("The fused HC up projection needs dense chunk rows and whole Q4_0X8 weight rows.")
    return {"streams": _pointer(streams), "inverse": _pointer(inverse), "norm_weight": _pointer(affine),
            "weight_bias": attrs["weight_bias"], "head": _pointer(head), "up_weight": _pointer(weight),
            "result": _pointer(result), "tokens": tokens, "packed": packed, "width": width, "rank": rank,
            "row_bytes": row_bytes, "stream_scale": attrs["stream_scale"], **_task_loop(raw)}


def _hc_pre_norm_call(raw):
    rows, row_bytes = dense_row_abi(_buffer(raw, "inputs", "down_weight")["abi"], "uint8")
    layout = raw["semantic_attrs"].get("weight_layout", "legacy")
    block_bytes = 34 if layout == "tiled_transposed_f16_codes" else 18
    if row_bytes != 8192 // 32 * block_bytes or rows not in (256, 260):
        raise CodegenError("HC down projection requires dense packed rows.")
    packed = 8192
    has_gates = rows > 256
    residual = bool(_parameter(raw, "inputs", "residual")["buffers"])
    result_names = ["norm", "head", *(("gates",) if has_gates else ()), *(("updated",) if residual else ())]
    result_widths = {"norm": packed, "head": 256, "gates": 4, "updated": packed}
    fields = {}
    for index, name in enumerate(result_names):
        binding = _buffer(raw, "outputs", f"result_{index}")
        if dense_row_abi(binding["abi"], "float32") != (1, result_widths[name]):
            raise CodegenError("HC normalization and down projection require dense result rows.")
        fields[name] = _pointer(binding)
    affine = _buffer(raw, "inputs", "norm_weight")["abi"]
    affine_shape = _static_shape(affine, "logical_shape")
    affine_strides = tuple(prod(affine_shape[i + 1:]) for i in range(len(affine_shape)))
    if (prod(affine_shape) != packed or affine["scalar_dtype"] not in ("float32", "bfloat16")
            or tuple(affine["scalar_storage_strides"]) != affine_strides
            or _static_shape(affine, "local_capacity_shape") != affine_shape):
        raise CodegenError("HC normalization requires dense packed affine weights.")
    for name in ("streams", "norm_weight", "down_weight", *(("residual",) if residual else ())):
        binding = _buffer(raw, "inputs", name)
        if name in ("streams", "residual") and dense_row_abi(binding["abi"], "float32") != (1, packed):
            raise CodegenError("HC normalization requires dense input streams.")
        fields[name] = _pointer(binding)
    return {**raw["semantic_attrs"], **fields, "rows": rows, "has_residual": residual,
            "legacy_layout": layout == "legacy", "f16_codes": block_bytes == 34}


def _norm_routed_arguments(raw, routed, tokens, width, injection_formals):
    dtype = routed["abi"]["scalar_dtype"]
    if "injection_3" in injection_formals:
        from flagmega.ir.ops.nn.moe.routed_experts import routed_parts_shape

        scores = _buffer(raw, "inputs", "injection_3")
        score_rows, routes = dense_token_abi(scores["abi"], "float32")
        if dtype not in ("float32", "bfloat16") or score_rows != tokens:
            raise CodegenError("HcPreNorm requires dense FP32 scores and FP32 or BF16 route parts.")
        dense_token_abi(routed["abi"], dtype)
        parts = tensor_type(dtype, _logical_dimensions(routed["abi"]))
        score_type = tensor_type("float32", _logical_dimensions(scores["abi"]))
        if routed_parts_shape(parts, score_type, parts_dtype=parts.dtype) != (score_type.shape[0], parts.shape[-1]):
            raise CodegenError("HcPreNorm route parts and scores must agree.")
        if parts.shape[-1].fixed_value != width:
            raise CodegenError("HcPreNorm route parts width must match its shared projection.")
        return {"routed_scores": _pointer(scores), "routes": routes, "routed_zero_start": dtype == "bfloat16"}
    if dtype not in ("float32", "int32") or dense_token_abi(routed["abi"], dtype) != (tokens, width):
        raise CodegenError("HcPreNorm requires dense routed rows.")
    return {"routed_acc_inverse": 1.0 / ROUTED_ACC_SCALE} if dtype == "int32" else {}


def _hc_pre_collapse_call(raw):
    layout = raw["semantic_attrs"].get("weight_layout", "legacy")
    block_bytes = 34 if layout == "tiled_transposed_f16_codes" else 18
    fields = {}
    for group, name, dtype, shape in (
        ("inputs", "norm_x", "float32", (1, 8192)),
        ("inputs", "head", "float32", (1, 256)),
        ("inputs", "up_weight", "uint8", (8192, 256 // 32 * block_bytes)),
        ("outputs", "result", "float32", (1, 2048)),
    ):
        binding = _buffer(raw, group, name)
        if dense_row_abi(binding["abi"], dtype) != shape:
            raise CodegenError("HC up projection and collapse require dense packed rows.")
        fields[name] = _pointer(binding)
    return {**raw["semantic_attrs"], **fields, "tile": raw["parameters"]["elements_per_program"],
            "vector_cores": raw["parameters"].get("vector_cores", 48), "legacy_layout": layout == "legacy",
            "f16_codes": block_bytes == 34}
