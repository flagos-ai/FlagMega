# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local routing, expert projection, and weighted reduction."""

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.layout.operand_bindings import _buffer, _next_power_of_two, _pointer, _static_shape
from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.codegen.triton.traits.quant_dequant import quant_dequant_trait
from flagmega.errors import CodegenError
from flagmega.ir import QuantizedTensorType
from flagmega.ir.types.distributed_inference import tensor_of

_FAMILIES = ("moe_route", "grouped_matmul", "moe_combine")
_TILE_N = 32


class MoeCandidateProvider:
    op_names = frozenset(f"nn.{family}" for family in _FAMILIES)

    def propose(self, node, context):
        from flagmega.codegen.triton.candidates.core import propose_ragged

        family = node.op.removeprefix("nn.")
        inputs = tuple(context.module.node_map[arg].type for arg in node.inputs)
        tokens = tensor_of(inputs[0]).shape[0]
        work = tokens
        params = {}
        if family == "grouped_matmul":
            weights = inputs[1]
            indices = tensor_of(inputs[2])
            routes, width = indices.shape[1], tensor_of(node.type).shape[2]
            work = tokens * routes.fixed_value * -(-width.fixed_value // _TILE_N)
            if isinstance(weights, QuantizedTensorType):
                if weights.layout.kind != "row_major" or not node.attrs["transpose_weight"]:
                    raise CodegenError("Grouped quantized matmul requires a row-major [E, N, K] weight bank.")
                try:
                    quant_dequant_trait(weights.encoding.name)
                except KeyError as error:
                    raise CodegenError(f"No Triton expert weight codec for {weights.encoding.name!r}.") from error
                params["encoding"] = weights.encoding.name
                params["experts"] = weights.shape[0].fixed_value
        elif family == "moe_combine":
            width = tensor_of(node.type).shape[1].fixed_value
            work = tokens * -(-width // _TILE_N)
        return propose_ragged(node, context, family, work, semantic_parameters=params)


def tile_implementations():
    return tuple(TritonImplementation(
        f"tir.{family}.local", family, "local", {"tile_n": _TILE_N},
        facts={"required_codegen_backend": "triton"},
    ) for family in _FAMILIES)


def _input(raw, name):
    return _buffer(raw, "inputs", name)


def _output(raw, name="result"):
    return _buffer(raw, "outputs", name)


def _shape(buffer):
    return _static_shape(buffer["abi"], "local_capacity_shape")


def _access(buffer, *coordinates):
    return f"{_pointer(buffer)} + ({emit_local_scalar_offset(buffer['abi'], coordinates)})"


def moe_route_call(raw):
    logits = _input(raw, "logits")
    indices = _output(raw, "result_0")
    weights = _output(raw, "result_1")
    attrs = raw["semantic_attrs"]
    groups = attrs["group_count"]
    per_group = _shape(logits)[1] // groups
    bias = _input(raw, "correction_bias") if len(raw["inputs"]) > 1 else None
    bias_axes = ("_fm_expert",) if bias is None or len(_shape(bias)) == 1 else ("_fm_token", "_fm_expert")
    return {
        **attrs,
        "per_group": per_group,
        "group_tile": _next_power_of_two(groups),
        "expert_tile": _next_power_of_two(per_group),
        "route_tile": _next_power_of_two(attrs["topk"]),
        "logits": _access(logits, "_fm_token", "_fm_expert"),
        "bias": _access(bias, *bias_axes) if bias is not None else None,
        "indices": _access(indices, "_fm_token", "_fm_route"),
        "weights": _access(weights, "_fm_token", "_fm_route"),
    }


def moe_combine_call(raw):
    values, weights = _input(raw, "values"), _input(raw, "weights")
    _, routes, width = _shape(values)
    tile = raw["parameters"]["tile_n"]
    return {
        "routes": routes, "width": width, "tile": tile, "tiles": -(-width // tile),
        "value_ptr": _access(values, "_fm_token", "_fm_route", "_fm_col"),
        "weights": _access(weights, "_fm_token", "_fm_route"),
        "output": _access(_output(raw), "_fm_token", "_fm_col"),
    }


def grouped_matmul_call(raw):
    source, weights, indices = (_input(raw, name) for name in ("value", "weights", "expert_indices"))
    result = _output(raw)
    _, routes, width = _shape(result)
    k = _shape(source)[-1]
    tile = raw["parameters"]["tile_n"]
    source_indices = ("_fm_token", "_fm_k") if len(_shape(source)) == 2 else ("_fm_token", "_fm_route", "_fm_k")
    transpose = raw["semantic_attrs"]["transpose_weight"]
    encoding = raw["parameters"].get("encoding")
    if encoding is None:
        experts = _shape(weights)[0]
        coordinates = ("_fm_expert", "_fm_col[:, None]", "_fm_k[None, :]") if transpose else (
            "_fm_expert", "_fm_k[None, :]", "_fm_col[:, None]",
        )
        load = f"tl.load({_access(weights, *coordinates)}, _fm_live, 0)"
        helper = ""
    else:
        experts = raw["parameters"]["experts"]
        trait = quant_dequant_trait(encoding)
        row = f"(_fm_expert * {width} + _fm_col[:, None])"
        load = trait.load(_pointer(weights), row, "_fm_k[None, :]", "_fm_live", k)
        helper = "\n".join((*trait.imports, trait.definition()))
    return {
        "experts": experts, "width": width, "k": k, "routes": routes, "k_tile": min(128, _next_power_of_two(k)),
        "tile": tile, "tiles": -(-width // tile), "expert_index": _access(indices, "_fm_token", "_fm_route"),
        "source": _access(source, *source_indices), "weight_load": load, "quant_helper": helper,
        "output": _access(result, "_fm_token", "_fm_route", "_fm_col"),
    }
