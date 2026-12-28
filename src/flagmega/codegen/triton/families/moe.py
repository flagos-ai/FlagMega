# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local routing, tiered bank staging, expert projection, and weighted reduction."""

from flagmega.codegen.triton.families.quantized_matmul import quantized_weight_parameters, weight_load
from flagmega.codegen.triton.layout.operand_bindings import (
    _buffer,
    _buffers,
    _next_power_of_two,
    _pointer,
    _static_shape,
)
from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.errors import CodegenError
from flagmega.ir import QuantizedTensorType
from flagmega.ir.bufferization.memory_pool import TieredWeightBankLayout
from flagmega.ir.types.distributed_inference import tensor_of

_NN_FAMILIES = ("moe_route", "grouped_matmul", "moe_combine")
_MEM_FAMILIES = ("bank_resolve", "bank_stage_async")
_TILE_N = 32


def _bank_component_offset(module, bank_id: str, component: int) -> tuple[int, int]:
    banks = module.metadata.get("tiered_banks", {})
    spec = banks.get(bank_id)
    if spec is None:
        return 0, 0
    layout = TieredWeightBankLayout(
        bank_id=bank_id,
        num_layers=int(spec["num_layers"]),
        num_experts=int(spec["num_experts"]),
        top_k=int(spec["top_k"]),
        component_shapes=tuple(tuple(s) for s in spec["component_shapes"]),
        logical_dtype=str(spec["logical_dtype"]),
        encoding=spec.get("encoding"),
        resident_count=spec.get("resident_count"),
        resident_ids=tuple(tuple(r) for r in spec["resident_ids"]) if "resident_ids" in spec else None,
    )
    offset, _ = layout.components[component]
    return offset, layout.slot_bytes


class MoeCandidateProvider:
    op_names = frozenset({*(f"nn.{f}" for f in _NN_FAMILIES), *(f"mem.{f}" for f in _MEM_FAMILIES)})

    def propose(self, node, context):
        from flagmega.codegen.triton.families.selection.core import propose_ragged

        if node.op.startswith("mem."):
            family = node.op.removeprefix("mem.")
            inputs = tuple(context.module.node_map[arg].type for arg in node.inputs)
            tokens = tensor_of(inputs[1]).shape[0]
            routes = tensor_of(inputs[1]).shape[1]
            params = dict(node.attrs)
            if family == "bank_stage_async":
                _, slot_bytes = _bank_component_offset(context.module, node.attrs["bank_id"], 0)
                params["slot_bytes"] = slot_bytes
            return propose_ragged(node, context, family, tokens * routes.fixed_value, semantic_parameters=params)

        family = node.op.removeprefix("nn.")
        inputs = tuple(context.module.node_map[arg].type for arg in node.inputs)
        tokens = tensor_of(inputs[0]).shape[0]
        work = tokens
        params = {}
        if family == "grouped_matmul":
            weights_node = context.module.node_map[node.inputs[1]]
            weights = inputs[1]
            indices = tensor_of(inputs[2])
            routes, width = indices.shape[1], tensor_of(node.type).shape[2]
            work = tokens * routes.fixed_value * -(-width.fixed_value // _TILE_N)
            if weights_node.op == "mem.bank_wait":
                bank_id = str(weights_node.attrs["bank_id"])
                component = int(weights_node.attrs["component"])
                comp_offset, slot_bytes = _bank_component_offset(context.module, bank_id, component)
                params.update(
                    indirect_bank=True,
                    bank_id=bank_id,
                    component=component,
                    component_offset=comp_offset,
                    slot_bytes=slot_bytes,
                    experts=int(weights_node.attrs["logical_shape"][0]),
                    logical_dtype=str(weights_node.attrs["logical_dtype"]),
                )
                if isinstance(weights, QuantizedTensorType):
                    params["encoding"] = weights.encoding.name
            elif isinstance(weights, QuantizedTensorType):
                if weights.layout.kind != "row_major" or not node.attrs["transpose_weight"]:
                    raise CodegenError("Grouped quantized matmul requires a row-major [E, N, K] weight bank.")
                params.update(quantized_weight_parameters(weights_node))
                params["experts"] = weights.shape[0].fixed_value
        elif family == "moe_combine":
            width = tensor_of(node.type).shape[1].fixed_value
            work = tokens * -(-width // _TILE_N)
        return propose_ragged(node, context, family, work, semantic_parameters=params)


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


def bank_resolve_call(raw):
    offsets = _input(raw, "bank_offsets")
    indices = _input(raw, "indices")
    layer_desc = _input(raw, "layer_desc")
    resolved = _output(raw, "result_0")
    miss = _output(raw, "result_1")
    attrs = raw["semantic_attrs"]
    routes = _shape(indices)[1]
    return {
        "layer_id": int(attrs["layer_id"]),
        "num_experts": int(attrs["num_experts"]),
        "routes": routes,
        "offsets_base": _pointer(offsets),
        "layer_desc_base": _pointer(layer_desc),
        "expert_index": _access(indices, "_fm_token", "_fm_route"),
        "resolved_out": _access(resolved, "_fm_token", "_fm_route"),
        "miss_out": _access(miss, "_fm_token", "_fm_route"),
    }


def bank_stage_async_call(raw):
    cold_bank = _input(raw, "cold_bank")
    miss_plan = _input(raw, "miss_plan")
    stage_buffer = _output(raw)
    routes = _shape(miss_plan)[1]
    return {
        "routes": routes,
        "slot_bytes": int(raw["parameters"].get("slot_bytes", 0)),
        "cold_base": _pointer(cold_bank),
        "miss_entry": _access(miss_plan, "_fm_token", "_fm_route"),
        "stage_base": _pointer(stage_buffer),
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
    source = _input(raw, "value")
    indices = _input(raw, "expert_indices")
    result = _output(raw)
    _, routes, width = _shape(result)
    k = _shape(source)[-1]
    tile = raw["parameters"]["tile_n"]
    source_indices = ("_fm_token", "_fm_k") if len(_shape(source)) == 2 else ("_fm_token", "_fm_route", "_fm_k")
    transpose = raw["semantic_attrs"]["transpose_weight"]
    encoding = raw["parameters"].get("encoding")
    if raw["parameters"].get("indirect_bank"):
        stage_base, slots, resident_base, cold_base = _buffers(raw, "inputs", "weights")
        logical_dtype = str(raw["parameters"].get("logical_dtype", "bfloat16"))
        triton_dt = {"bfloat16": "tl.bfloat16", "float16": "tl.float16", "float32": "tl.float32"}[logical_dtype]
        return {
            "indirect_bank": True,
            "encoding": encoding,
            "triton_dtype": triton_dt,
            "component_offset": int(raw["parameters"]["component_offset"]),
            "slot_bytes": int(raw["parameters"]["slot_bytes"]),
            "experts": int(raw["parameters"]["experts"]),
            "width": width, "k": k, "routes": routes,
            "k_tile": min(int(raw["parameters"].get("tile_k", 128)), _next_power_of_two(k)),
            "tile": tile, "tiles": -(-width // tile),
            "expert_index": _access(indices, "_fm_token", "_fm_route"),
            "resolved_slot": _access(slots, "_fm_token", "_fm_route"),
            "resident_base": _pointer(resident_base),
            "stage_base": _pointer(stage_base),
            "cold_base": _pointer(cold_base),
            "source": _access(source, *source_indices),
            "output": _access(result, "_fm_token", "_fm_route", "_fm_col"),
        }
    weights = _input(raw, "weights")
    if encoding is None:
        experts = _shape(weights)[0]
        coordinates = ("_fm_expert", "_fm_col[:, None]", "_fm_k[None, :]") if transpose else (
            "_fm_expert", "_fm_k[None, :]", "_fm_col[:, None]",
        )
        load = f"tl.load({_access(weights, *coordinates)}, _fm_live, 0)"
        helper = ""
    else:
        experts = raw["parameters"]["experts"]
        load, helper = weight_load(raw, "weights", width, k, expert="_fm_expert")
    return {
        "indirect_bank": False,
        "experts": experts, "width": width, "k": k, "routes": routes,
        "k_tile": min(int(raw["parameters"].get("tile_k", 128)), _next_power_of_two(k)),
        "tile": tile, "tiles": -(-width // tile), "expert_index": _access(indices, "_fm_token", "_fm_route"),
        "source": _access(source, *source_indices), "weight_load": load, "quant_helper": helper,
        "output": _access(result, "_fm_token", "_fm_route", "_fm_col"),
    }
