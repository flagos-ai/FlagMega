# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton gdn q8."""

from __future__ import annotations

from flagmega.codegen.triton.renderers.common import _buffer, _buffers, _checked_native_views, _static_shape
from flagmega.errors import CodegenError


def _gdn_fused_q8_call(raw):
    from flagmega.codegen.triton.candidates.recurrent.gdn_fused_q8 import (
        conv_heads_per_cta,
        convolution_tasks,
        native_geometry_supported,
        workspaces_for,
    )
    from flagmega.dialects.quantized.iq4_xs_q8_1.ops.gdn_fused_q8 import BF16_F32, geometry_from_shapes
    from flagmega.errors import IRSchemaError

    def shape(binding):
        return _static_shape(binding["abi"], "logical_shape")

    weight = _buffer(raw, "inputs", "conv_weight")
    conv_state, rec_state = _buffers(raw, "inputs", "state")
    try:
        geometry = geometry_from_shapes(
            *(shape(_buffer(raw, "inputs", name)) for name in ("qkv", "z", "projection_input")),
            shape(conv_state), shape(rec_state),
            conv_state["abi"]["scalar_lane_count"], rec_state["abi"]["scalar_lane_count"],
        )
    except IRSchemaError as error:
        raise CodegenError("Invalid SM120 fused GDN geometry.") from error
    key_tile, value_tile = raw["parameters"]["tile_state"]
    if (not native_geometry_supported(geometry) or shape(weight) not in geometry.conv_weight_shapes
            or key_tile != geometry.key_dim or value_tile not in (8, 16) or geometry.value_dim % value_tile):
        raise CodegenError("Invalid SM120 fused GDN convolution or state tile.")
    rows = geometry.rows
    conv_heads = conv_heads_per_cta(geometry)
    prep_grid = geometry.num_value_heads + convolution_tasks(geometry)
    if raw["parameters"].get("prep_grid", prep_grid) != prep_grid:
        raise CodegenError("Invalid SM120 fused GDN prep grid.")
    workspaces = workspaces_for(rows, geometry.conv_channels, geometry.num_value_heads, geometry.value_dim)
    state_specs = geometry.state_views
    views = {name: (_buffer(raw, "inputs", name), spec) for name, spec in geometry.tensor_views.items()}
    views.update({name: (_buffer(raw, "workspaces", name), spec) for name, spec in workspaces.items()})
    views.update(conv_weight=(weight, (BF16_F32, shape(weight))),
                 conv_state=(conv_state, state_specs["convolution"]),
                 rec_state=(rec_state, state_specs["recurrent"]),
                 result=(_buffer(raw, "outputs", "result_0"), geometry.q8_view))
    state_out = any(parameter["formal"] == "state_out" for parameter in raw["inputs"])
    state_views = {"conv_state", "rec_state"}
    writable = {"result", *workspaces}
    if state_out:
        views.update(conv_state_out=(_buffer(raw, "inputs", "state_out", 0), state_specs["convolution"]),
                     rec_state_out=(_buffer(raw, "inputs", "state_out", 1), state_specs["recurrent"]))
        writable.update(("conv_state_out", "rec_state_out"))
        state_views.update(("conv_state_out", "rec_state_out"))
    else:
        writable.update(state_views)
    pointers = {"conv_state_out": "None", "rec_state_out": "None"}
    pointers.update(_checked_native_views(raw, views, writable=writable,
                                          label="SM120 GDN Fused Q8", alignment=16, layer_slices=state_views,
                                          state_alias_input="state_out" if state_out else "state"))
    attrs = raw["semantic_attrs"]
    return {
        **pointers, "value_tile": value_tile, "rows": rows,
        "prep_conv_heads_per_cta": conv_heads, "prep_grid": prep_grid,
        "conv_channels": geometry.conv_channels, "hidden_k": geometry.hidden_k,
        "num_key_heads": geometry.num_key_heads, "num_value_heads": geometry.num_value_heads,
        "key_dim": geometry.key_dim, "value_dim": geometry.value_dim,
        "conv_kernel_size": geometry.conv_kernel_size,
        "unroll_m": raw["parameters"].get("unroll_m", False),
        "head_contiguous": raw["parameters"].get("head_contiguous", False),
        "round_products": attrs["round_products"],
        "round_before_activation": attrs["round_before_activation"],
        "current_first": attrs["accumulation_order"] == "current_first",
        "qk_norm_add": attrs["qk_norm_mode"] == "add",
        "qk_norm_epsilon": repr(attrs["qk_norm_epsilon"]),
        "epsilon": repr(attrs["epsilon"]),
        "round_beta": attrs["round_beta"],
        "round_core": attrs["round_core"],
        "sigmoid_only": attrs["output_gate"] == "sigmoid",
        "tiled_value_heads": attrs["value_head_order"] == "tiled",
    }
