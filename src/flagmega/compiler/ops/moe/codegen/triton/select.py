# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local routing, tiered bank staging, expert projection, and weighted reduction."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import register_builtin_family_encoder
from flagmega.compiler.core.codegen.triton.families.selection.core import register_triton_candidate_provider
from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
    is_portable_variant,
    select_scheduled_implementation,
)
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import (
    _buffer,
    _buffers,
    _next_power_of_two,
    _pointer,
    _scalar_expression,
    _static_shape,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.compiler.ops.moe.codegen.triton.grouped_packed import bind_grouped_packed, propose_grouped_packed
from flagmega.compiler.ops.tensor.codegen.triton.quantize import quantized_weight_parameters, weight_load
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.errors import CodegenError
from flagmega.ir import QuantizedTensorType
from flagmega.ir.bufferization.memory_pool import TieredWeightBankLayout
from flagmega.ir.types.distributed_inference import tensor_of

_NN_FAMILIES = ("moe_route", "grouped_matmul", "moe_combine")
_MEM_FAMILIES = ("bank_resolve", "bank_stage_async")
_TILE_N = 32


def _bank_layout(module, bank_id: str) -> TieredWeightBankLayout | None:
    banks = module.metadata.get("tiered_banks", {})
    spec = banks.get(bank_id)
    if spec is None:
        return None
    return TieredWeightBankLayout(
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


def _bank_stage_owned_by_routed_mlp(module, stage_id: str) -> bool:
    waits = [n.id for n in module.nodes if stage_id in n.inputs]
    if not waits or not all(module.node_map[wid].op == "mem.bank_wait" for wid in waits):
        return False
    wait_set = set(waits)
    consumers = [n for n in module.nodes if wait_set.intersection(n.inputs)]
    return bool(consumers) and all(
        n.op == "builtin.fused_region"
        and (n.attrs.get("schedule_hint") or {}).get("fusion_kind") == "routed_nvfp4_mlp"
        for n in consumers
    )


def _bank_component_offset(module, bank_id: str, component: int) -> tuple[int, int]:
    layout = _bank_layout(module, bank_id)
    if layout is None:
        return 0, 0
    offset, _ = layout.components[component]
    return offset, layout.slot_bytes


@register_triton_candidate_provider
class MoeCandidateProvider:
    op_names = frozenset({*(f"nn.{f}" for f in _NN_FAMILIES), *(f"mem.{f}" for f in _MEM_FAMILIES)})

    def propose(self, node, context):
        from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

        if node.op.startswith("mem."):
            family = node.op.removeprefix("mem.")
            inputs = tuple(context.module.node_map[arg].type for arg in node.inputs)
            tokens = tensor_of(inputs[1]).shape[0]
            routes = tensor_of(inputs[1]).shape[1]
            params = dict(node.attrs)
            layout = _bank_layout(context.module, node.attrs["bank_id"])
            if family == "bank_stage_async":
                slot_bytes = layout.slot_bytes if layout is not None else 0
                params["slot_bytes"] = slot_bytes
                m_max = tokens.fixed_value if tokens.is_fixed else (tokens.maximum or 1)
                params["stage_all_tokens"] = len(node.inputs) >= 4 and m_max <= 16
                impls = context.implementations(family, node=node)
                if m_max > 16 and _bank_stage_owned_by_routed_mlp(context.module, node.id):
                    params["skip_stage"] = True
                    return propose_ragged(
                        node, context, family, 1,
                        implementations=impls or None, semantic_parameters=params,
                    )
                if params["stage_all_tokens"]:
                    params["compute_num_warps"] = 8
                    return propose_ragged(
                        node, context, family, 4,
                        implementations=impls or None, semantic_parameters=params,
                    )
                stage_chunks = int(impls[0].parameters.get("stage_chunks", 1)) if impls else 1
                return propose_ragged(
                    node, context, family, routes.fixed_value * stage_chunks,
                    implementations=impls or None, semantic_parameters=params,
                )
            m_max = tokens.fixed_value if tokens.is_fixed else (tokens.maximum or 1)
            use_clock_cache = (
                bool(node.attrs.get("cache_enabled"))
                and layout is not None
                and layout.slot_bytes > 0
                and m_max <= 16
            )
            if use_clock_cache:
                params["use_clock_cache"] = True
                params["num_layers"] = layout.num_layers
                params["slot_bytes"] = layout.slot_bytes
                return propose_ragged(node, context, family, 1, semantic_parameters=params)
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
            source = tensor_of(inputs[0])
            routes, width = indices.shape[1], tensor_of(node.type).shape[2]
            k_dim = source.shape[-1]
            work = tokens * routes.fixed_value * -(-width.fixed_value // _TILE_N)
            if weights_node.op == "mem.bank_wait":
                bank_id = str(weights_node.attrs["bank_id"])
                component = int(weights_node.attrs["component"])
                comp_offset, slot_bytes = _bank_component_offset(context.module, bank_id, component)
                experts = int(weights_node.attrs["logical_shape"][0])
                params.update(
                    indirect_bank=True,
                    bank_id=bank_id,
                    component=component,
                    component_offset=comp_offset,
                    slot_bytes=slot_bytes,
                    experts=experts,
                    logical_dtype=str(weights_node.attrs["logical_dtype"]),
                )
                if isinstance(weights, QuantizedTensorType):
                    params["encoding"] = weights.encoding.name
                    selected = _select_grouped_nvfp4_variant(
                        node, context, tokens, routes.fixed_value, width.fixed_value,
                        k_dim.fixed_value, experts, source.dtype, params,
                    )
                    if selected is not None:
                        impl, sched_work, sched_params = selected
                        return propose_ragged(
                            node, context, family, sched_work,
                            implementations=(impl,), semantic_parameters=sched_params,
                        )
            elif isinstance(weights, QuantizedTensorType):
                if weights.layout.kind != "row_major" or not node.attrs["transpose_weight"]:
                    raise CodegenError("Grouped quantized matmul requires a row-major [E, N, K] weight bank.")
                params.update(quantized_weight_parameters(weights_node))
                params["experts"] = weights.shape[0].fixed_value
                if (native := propose_grouped_packed(node, context, source, params)) is not None:
                    return native
            portable = tuple(
                impl for impl in context.implementations(family, node=node) if is_portable_variant(impl.variant)
            )
            return propose_ragged(
                node, context, family, work, implementations=portable or None, semantic_parameters=params,
            )
        elif family == "moe_combine":
            width = tensor_of(node.type).shape[1].fixed_value
            work = tokens * -(-width // _TILE_N)
        return propose_ragged(node, context, family, work, semantic_parameters=params)


def _select_grouped_nvfp4_variant(node, context, tokens, routes, width, k, experts, dtype, params):
    hardware = getattr(context.target, "hardware", None)
    if hardware is None or params.get("encoding") != "nvfp4" or context.codegen_backend not in (None, "triton"):
        return None
    m_max = tokens.fixed_value if tokens.is_fixed else (tokens.maximum or 1)
    candidates = context.implementations("grouped_matmul", node=node)
    problem = ScheduleProblem("grouped_matmul", m=m_max, n=width, k=k, dtype=dtype, weight_encoding="nvfp4")
    impl, rule = select_scheduled_implementation(
        hardware,
        candidates,
        problem,
        predicate=lambda c: c.contract.get("weight_encoding") == "nvfp4",
    )
    if impl is None or rule is None or is_portable_variant(impl.variant):
        return None
    scheme = impl.contract.get("kernel_scheme")
    if scheme == "grouped_nvfp4_mma":
        bm, bn, bk = rule.candidate.tile_m, rule.candidate.tile_n, rule.candidate.tile_k
        if k % bk != 0:
            return None
        total_tiles_n = -(-width // bn)
        n_per_cta = max(1, min(int(rule.extra_param("n_tiles_per_cta", 1)), total_tiles_n))
        n_groups = -(-total_tiles_n // n_per_cta)
        bound = {
            **params,
            "kernel_scheme": scheme,
            "tile_m": bm,
            "tile_n": bn,
            "tile_k": bk,
            "n_tiles_per_cta": n_per_cta,
            "num_stages": rule.candidate.num_stages,
            "compute_num_warps": rule.candidate.num_warps,
        }
        return impl, experts * n_groups, bound
    if scheme == "grouped_nvfp4_gemv":
        tn = rule.candidate.tile_n
        max_tk = int(impl.contract.get("max_tile_k", 256))
        tk = min(max_tk, rule.candidate.tile_k)
        if k % tk != 0:
            tk = 64 if k % 64 == 0 else 16
        bound = {
            **params,
            "kernel_scheme": scheme,
            "tile_n": tn,
            "tile_k": tk,
            "compute_num_warps": rule.candidate.num_warps,
        }
        return impl, tokens * routes * -(-width // tn), bound
    return None


def _input(raw, name):
    return _buffer(raw, "inputs", name)


def _output(raw, name="result"):
    return _buffer(raw, "outputs", name)


def _shape(buffer):
    return _static_shape(buffer["abi"], "local_capacity_shape")


def _access(buffer, *coordinates):
    return f"{_pointer(buffer)} + ({emit_local_scalar_offset(buffer['abi'], coordinates)})"


@register_builtin_family_encoder('moe_route')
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


@register_builtin_family_encoder('bank_resolve')
def bank_resolve_call(raw):
    offsets = _input(raw, "bank_offsets")
    indices = _input(raw, "indices")
    layer_desc = _input(raw, "layer_desc")
    resolved = _output(raw, "result_0")
    miss = _output(raw, "result_1")
    attrs = raw["semantic_attrs"]
    params = raw.get("parameters", {})
    routes = _shape(indices)[1]
    use_clock_cache = bool(params.get("use_clock_cache", False))
    idx_strides = indices["abi"]["scalar_storage_strides"]
    res_strides = resolved["abi"]["scalar_storage_strides"]
    miss_strides = miss["abi"]["scalar_storage_strides"]
    extra = (
        {
            "quant_helper": (
                "from flagmega.compiler.ops.moe.codegen.triton.kernels.portable.bank_clock_cache "
                "import clock_bank_resolve as _clock_bank_resolve"
            ),
            "indices_ptr": _pointer(indices),
            "resolved_ptr": _pointer(resolved),
            "miss_ptr": _pointer(miss),
            "idx_tok_stride": idx_strides[0],
            "idx_route_stride": idx_strides[1],
            "res_tok_stride": res_strides[0],
            "res_route_stride": res_strides[1],
            "miss_tok_stride": miss_strides[0],
            "miss_route_stride": miss_strides[1],
        }
        if use_clock_cache
        else {}
    )
    layer_id_attr = attrs.get("layer_id")
    if layer_id_attr is not None:
        layer_id_expr: int | str = int(layer_id_attr)
    else:
        layer_id_expr = _scalar_expression(raw["inputs"][3]["buffers"][0])
    return {
        "layer_id": layer_id_expr,
        "num_experts": int(attrs["num_experts"]),
        "num_layers": int(params.get("num_layers", 1)),
        "slot_bytes": int(params.get("slot_bytes", 0)),
        "use_clock_cache": use_clock_cache,
        "tokens": emit_active_extent(indices["abi"], 0),
        "routes": routes,
        "offsets_base": _pointer(offsets),
        "layer_desc_base": _pointer(layer_desc),
        "expert_index": _access(indices, "_fm_token", "_fm_route"),
        "resolved_out": _access(resolved, "_fm_token", "_fm_route"),
        "miss_out": _access(miss, "_fm_token", "_fm_route"),
        **extra,
    }


@register_builtin_family_encoder('bank_stage_async')
def bank_stage_async_call(raw):
    cold_bank = _input(raw, "cold_bank")
    miss_plan = _input(raw, "miss_plan")
    stage_buffer = _output(raw)
    routes = _shape(miss_plan)[1]
    params = raw["parameters"]
    stage_chunks = int(params.get("stage_chunks", 1))
    stage_vec_bytes = int(params.get("stage_vec_bytes", 128))
    has_targets = len(raw["inputs"]) >= 4
    stage_all_tokens = bool(params.get("stage_all_tokens", False)) and has_targets
    extra = {
        "quant_helper": (
            "from flagmega.compiler.ops.moe.codegen.triton.kernels.portable.bank_clock_cache "
            "import stage_bank_flat as _stage_bank_flat, stage_bank_slot as _stage_bank_slot"
        ),
    }
    if has_targets:
        resolved_slots = raw["inputs"][2]["buffers"][0]
        resident_bank = raw["inputs"][3]["buffers"][0]
        miss_strides = miss_plan["abi"]["scalar_storage_strides"]
        slot_strides = resolved_slots["abi"]["scalar_storage_strides"]
        extra.update(
            {
                "has_resident_target": True,
                "stage_all_tokens": stage_all_tokens,
                "tokens": emit_active_extent(miss_plan["abi"], 0),
                "miss_ptr": _pointer(miss_plan),
                "slots_ptr": _pointer(resolved_slots),
                "miss_tok_stride": miss_strides[0],
                "miss_route_stride": miss_strides[1],
                "slot_tok_stride": slot_strides[0],
                "slot_route_stride": slot_strides[1],
                "miss_entry_tok": _access(miss_plan, "_fm_token", "_fm_route"),
                "slot_entry_tok": _access(resolved_slots, "_fm_token", "_fm_route"),
                "resident_base": _pointer(resident_bank),
            }
        )
    return {
        "routes": routes,
        "slot_bytes": int(params.get("slot_bytes", 0)),
        "stage_chunks": stage_chunks,
        "stage_vec_bytes": stage_vec_bytes,
        "skip_stage": bool(params.get("skip_stage", False)),
        "cold_base": _pointer(cold_bank),
        "miss_entry": _access(miss_plan, "0", "_fm_route"),
        "stage_base": _pointer(stage_buffer),
        **extra,
    }


@register_builtin_family_encoder('moe_combine')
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


@register_builtin_family_encoder('grouped_matmul')
def grouped_matmul_call(raw):
    from flagmega.compiler.core.codegen.triton.families.bindings.common import _triton_dtype

    source = _input(raw, "value")
    indices = _input(raw, "expert_indices")
    result = _output(raw)
    _, routes, width = _shape(result)
    k = _shape(source)[-1]
    tile = raw["parameters"]["tile_n"]
    source_is_3d = len(_shape(source)) == 3
    source_indices = ("_fm_token", "_fm_route", "_fm_k") if source_is_3d else ("_fm_token", "_fm_k")
    transpose = raw["semantic_attrs"]["transpose_weight"]
    encoding = raw["parameters"].get("encoding")
    variant = raw.get("variant", "portable")
    if raw["parameters"].get("indirect_bank"):
        stage_base, slots, resident_base, cold_base = _buffers(raw, "inputs", "weights")
        logical_dtype = str(raw["parameters"].get("logical_dtype", "bfloat16"))
        triton_dt = {"bfloat16": "tl.bfloat16", "float16": "tl.float16", "float32": "tl.float32"}[logical_dtype]
        out_dt = _triton_dtype(str(result["abi"]["scalar_dtype"]))
        base = {
            "indirect_bank": True,
            "encoding": encoding,
            "triton_dtype": triton_dt,
            "output_dtype": out_dt,
            "component_offset": int(raw["parameters"]["component_offset"]),
            "slot_bytes": int(raw["parameters"]["slot_bytes"]),
            "experts": int(raw["parameters"]["experts"]),
            "width": width, "k": k, "routes": routes,
            "route_tile": _next_power_of_two(routes),
            "tokens": emit_active_extent(result["abi"], 0),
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
        if variant == "nvfp4_mma":
            src_strides = source["abi"]["scalar_storage_strides"]
            out_strides = result["abi"]["scalar_storage_strides"]
            tile_n = int(raw["parameters"]["tile_n"])
            total_tiles_n = -(-width // tile_n)
            n_per_cta = max(1, min(int(raw["parameters"].get("n_tiles_per_cta", 1)), total_tiles_n))
            n_groups = -(-total_tiles_n // n_per_cta)
            return {
                **base,
                "quant_helper": (
                    "from flagmega.compiler.ops.moe.codegen.triton.kernels.portable.grouped_nvfp4 "
                    "import nvfp4_grouped_mma_tile as _nvfp4_grouped_mma_tile"
                ),
                "tile_m": int(raw["parameters"]["tile_m"]),
                "tile_n": tile_n,
                "tile_k": int(raw["parameters"]["tile_k"]),
                "n_tiles_per_cta": n_per_cta,
                "n_groups": n_groups,
                "num_stages": int(raw["parameters"].get("num_stages", 2)),
                "indices_ptr": _pointer(indices),
                "slots_ptr": _pointer(slots),
                "source_ptr": _pointer(source),
                "output_ptr": _pointer(result),
                "source_is_3d": source_is_3d,
                "source_tok_stride": src_strides[0],
                "source_route_stride": src_strides[1] if source_is_3d else 0,
                "output_tok_stride": out_strides[0],
                "output_route_stride": out_strides[1],
            }
        if variant == "nvfp4_gemv":
            src_strides = source["abi"]["scalar_storage_strides"]
            out_strides = result["abi"]["scalar_storage_strides"]
            return {
                **base,
                "quant_helper": (
                    "from flagmega.compiler.ops.moe.codegen.triton.kernels.portable.grouped_nvfp4 "
                    "import nvfp4_grouped_gemv_tile as _nvfp4_grouped_gemv_tile"
                ),
                "tile_k": int(raw["parameters"]["tile_k"]),
                "source_ptr": _pointer(source),
                "output_ptr": _pointer(result),
                "source_is_3d": source_is_3d,
                "source_tok_stride": src_strides[0],
                "source_route_stride": src_strides[1] if source_is_3d else 0,
                "output_tok_stride": out_strides[0],
                "output_route_stride": out_strides[1],
            }
        return base
    weights = _input(raw, "weights")
    if variant in ("sm90_iq4_xs_gemv", "c220_q4_0_gemv"):
        return bind_grouped_packed(raw["parameters"], source, weights, indices, result, routes, width, k)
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
