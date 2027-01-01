# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind the head-local delta update to its state and projected gate buffers."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _next_power_of_two,
    _pointer,
    _triton_dtype,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.compiler.ops.recurrent.codegen.triton.bindings.ragged import _gdn_state
from flagmega.ir import type_from_data
from flagmega.ir.schemas.states.gdn import is_ragged_gdn_type


@register_builtin_family_encoder('gated_delta_net')
def gated_delta_net_call(raw):
    attrs = raw["semantic_attrs"]
    qkv = _buffer(raw, "inputs", "qkv")
    beta = _buffer(raw, "inputs", "b_weight")
    result = _buffer(raw, "outputs", "result_0")
    kda = attrs.get("variant") == "kda"
    deferred = attrs.get("deferred_updates", False)
    state = _buffer(raw, "inputs", "state", 0 if kda else 1)
    state_type = next(item.get("type") for item in raw["inputs"] if item["formal"] == "state")
    ragged = state_type is not None and is_ragged_gdn_type(type_from_data(state_type))
    target = _buffer(raw, "outputs", "result_1") if kda else state
    state_out = next((item["buffers"] for item in raw["inputs"] if item["formal"] == "state_out"), ())
    if state_out and not deferred:
        target = state_out[1]
    state_fields = _gdn_state(raw, 1) if ragged else {"state": _pointer(state), "state_out": _pointer(target)}
    if deferred:
        updates = state_out[0]
        state_fields.update(updates=_pointer(updates), update_capacity=updates["abi"]["local_capacity_shape"][-3])
    if kda:
        activation = _buffer(raw, "inputs", "projection_input")
        state_fields.update(
            forget_input=_pointer(activation), forget_width=activation["abi"]["local_capacity_shape"][1],
            forget_dtype=_triton_dtype(activation["abi"]["scalar_dtype"]), lower_bound=repr(attrs["lower_bound"]),
        )
    heads, dk, dv = (attrs[key] for key in ("num_value_heads", "key_head_dim", "value_head_dim"))
    full_tile_v = _next_power_of_two(dv)
    tile_v = 32 if (not deferred and full_tile_v > 32) else full_tile_v
    v_chunks = full_tile_v // tile_v
    state_buffers = next((item["buffers"] for item in raw["inputs"] if item["formal"] == "state"), ())
    transactional = (
        bool(raw.get("parameters", {}).get("transactional_verify"))
        and not kda
        and not ragged
        and len(state_buffers) >= 6
    )
    trace_fields = (
        {
            "transactional_verify": True,
            "trace_k": _pointer(state_buffers[3]),
            "trace_delta": _pointer(state_buffers[4]),
            "trace_decay": _pointer(state_buffers[5]),
            "trace_tokens": int(state_buffers[5]["abi"]["local_capacity_shape"][-2]),
            "lazy_gdn_commit": bool(raw["parameters"].get("lazy_gdn_commit")),
        }
        if transactional
        else {"transactional_verify": False}
    )
    extra: dict[str, object] = {}
    chunk_size = int(raw.get("parameters", {}).get("chunk_size", 32))
    if raw.get("variant") == "sm120_chunked_wy":
        invert = (("invert", (216, 1, 1), 4, None),) if raw.get("parameters", {}).get("wy_invert") else ()
        extra = {
            "wy": _pointer(_buffer(raw, "workspaces", "wy")),
            "wy_qk": _pointer(_buffer(raw, "workspaces", "wy_qk")),
            "wy_core": _pointer(_buffer(raw, "workspaces", "wy_core")),
            "native_phases": (
                ("prepare", (216, 1, 1), 4, None),
                *invert,
                ("update", (heads * 4, 1, 1), 4, None),
                ("norm", (216, 1, 1), 4, None),
            ),
        }
    return {
        **state_fields,
        **trace_fields,
        **extra,
        **{name: _pointer(_buffer(raw, "inputs", name))
           for name in ("qkv", "z", "b_weight", "a_weight", "a_log", "dt_bias", "norm_weight")},
        "output": _pointer(result), "ragged": ragged, "kda": kda, "deferred": deferred,
        "tokens": emit_active_extent(result["abi"], 0),
        "key_heads": attrs["num_key_heads"], "heads": heads, "dk": dk, "dv": dv,
        "tile_k": _next_power_of_two(dk), "tile_v": tile_v, "full_tile_v": full_tile_v,
        "v_chunks": v_chunks, "chunk_size": chunk_size,
        "in_place_state": state_fields["state"] == state_fields["state_out"],
        "qkv_stride": qkv["abi"]["scalar_storage_strides"][0],
        "qkv_dtype": _triton_dtype(qkv["abi"]["scalar_dtype"]),
        "gate_dtype": _triton_dtype(beta["abi"]["scalar_dtype"]),
        "output_dtype": _triton_dtype(result["abi"]["scalar_dtype"]),
        "tiled": attrs.get("value_head_order") == "tiled", "add_epsilon": attrs["qk_norm_mode"] == "add",
        "round_qk": attrs["round_normalized_qk"], "round_beta": attrs["round_beta"],
        "round_core": attrs["round_core"], "sigmoid_gate": attrs.get("output_gate") == "sigmoid",
        "epsilon": repr(attrs["epsilon"]), "qk_epsilon": repr(attrs["qk_norm_epsilon"]),
    }
