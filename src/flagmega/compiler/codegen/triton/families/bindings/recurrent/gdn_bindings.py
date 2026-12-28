# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton gdn bindings."""

from __future__ import annotations

from flagmega.compiler.codegen.triton.families.bindings.common import (
    _buffer,
    _checked_native_views,
    _parameter,
    _pointer,
    _static_shape,
    _tensor_type,
)
from flagmega.compiler.codegen.triton.layout.single_owner import corex_gdn_recipe, is_corex_platform
from flagmega.errors import CodegenError
from flagmega.ir import DType, VectorType, type_from_data
from flagmega.ir.schemas.states.gdn import is_ragged_gdn_type


def _gdn_state_pointer(raw, state):
    state_type = _parameter(raw, "inputs", "state").get("type")
    pointer = _pointer(state)
    if state_type is None or not is_ragged_gdn_type(type_from_data(state_type)):
        return pointer
    slots = _pointer(_buffer(raw, "inputs", "state", 2))
    slot_stride = state["abi"]["scalar_storage_strides"][1]
    return f"({pointer} + tl.load({slots}).to(tl.int64) * {slot_stride})"


def _gdn_sm120_views(raw, specs):
    return _checked_native_views(
        raw, specs, writable={"result", "state", "normalized_qkv", "beta", "gate", "core_scratch"},
        label="SM120 GDN", alignment=16, layer_slices={"state"})


def _has_corex_gdn_tiles(raw, family):
    return (raw["parameters"].get("corex_gdn_tiles")
            or raw.get("implementation") == f"tir.{family}.corex_tiles"
            or (is_corex_platform(raw.get("platform")) and raw["variant"] == "persistent"
                and "task_mapping" in raw["parameters"]))


def _corex_gdn_tiles(raw, family, result, operand_views, writable):
    parameters = raw["parameters"]
    result_type = _tensor_type(result["abi"])
    state_type = type_from_data(_parameter(raw, "inputs", "state")["type"])
    recipe = corex_gdn_recipe(family, result_type, state_type, raw["semantic_attrs"])
    if (not is_corex_platform(raw.get("platform")) or raw["variant"] != "persistent"
            or not parameters.get("corex_gdn_tiles") or recipe is None
            or parameters.get("task_mapping") != recipe.to_data()
            or raw["facts"].get("requires") or raw["facts"].get("internal_grid_barriers") != 0):
        raise CodegenError("CoreX GDN requires its ordinary single-owner tile launch.")
    _checked_native_views(raw, {
        **operand_views,
        "convolution": (_buffer(raw, "inputs", "state", 0), (VectorType(DType.BFLOAT16, (8,)), (1, 1024, 3))),
        "recurrent": (_buffer(raw, "inputs", "state", 1), (VectorType(DType.FLOAT32, (4,)), (1, 32, 128, 32))),
    }, writable=writable, label="CoreX GDN", alignment=1, layer_slices={"convolution", "recurrent"})
    return {"channel_tile_cta": True, "task_launch_recipe": recipe.to_data(), "requires_task_launch": True}


def _token_state_pointers(raw, field: int) -> tuple[str, ...]:
    """Pointers to one field of the refs that receive the state after each token but the last."""
    if not raw.get("semantic_attrs", {}).get("token_states"):
        return ()
    buffers = [buffer for item in raw["inputs"]
               if item["formal"] == "state_out" or item["formal"].startswith("state_out_")
               for buffer in item["buffers"]]
    if not buffers or len(buffers) % 2:
        raise CodegenError("GDN token states need both state fields of every ref.")
    return tuple(_pointer(buffers[index + field]) for index in range(0, len(buffers), 2))


def _gdn_updates(raw) -> dict[str, object]:
    """The per-token updates a verify step applies first and then replaces with its own."""
    if not raw.get("semantic_attrs", {}).get("deferred_updates"):
        return {}
    updates = _buffer(raw, "inputs", "state_out")
    _, capacity, _, record = _static_shape(updates["abi"], "logical_shape")
    return {"updates": _pointer(updates), "update_capacity": capacity, "update_record": record}
