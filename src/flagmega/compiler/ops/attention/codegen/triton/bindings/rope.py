# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rope."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _access_in_result_domain,
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _pointer,
    _scalar_local_domain,
    _static_shape,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.layout.distributed import (
    _owner_local_operand_offset,
    _tensor_output_writer_active,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import (
    emit_local_scalar_offset,
)


@register_builtin_family_encoder('rotary_embedding')
def _rotary_embedding_call(raw) -> dict[str, object]:
    state = tuple(
        _buffer(raw, "inputs", "state", index) for index in range(5)
    )
    attrs = raw.get("semantic_attrs", {})
    packed = bool(attrs.get("packed"))
    cosine = _buffer(raw, "outputs", "result" if packed else "result_0")
    sine = cosine if packed else _buffer(raw, "outputs", "result_1")
    cosine_abi = cosine["abi"]
    domain = _scalar_local_domain(cosine_abi, "rotary_offsets")
    lanes = int(cosine_abi.get("scalar_lane_count", 1))
    dimension = domain["logical_coordinates"][-1]
    if lanes != 1:
        dimension = f"(({dimension}) * {lanes} + ({domain['lane_coordinate']}))"
    cache_shape = _static_shape(state[0]["abi"], "logical_shape")
    frequencies = tuple(float(value) for value in attrs.get("inverse_frequencies", ()))
    # Paged positions are bounded by the typed cache capacity. NVIDIA's
    # accurate finite-angle reduction therefore needs no Payne-Hanek array.
    bounded_accurate = (bool(raw["parameters"].get("bounded_accurate_trig", False))
                        and attrs.get("math_mode") == "accurate" and bool(frequencies)
                        and len(cache_shape) == 6
                        and cache_shape[0] * cache_shape[3] * max(frequencies) < 105615.0)
    cache_parameters = tuple(p for p in raw.get("inputs", ())
                             if isinstance(p, Mapping) and p.get("formal") == "cache")
    cache_bindings = () if not cache_parameters else tuple(cache_parameters[0].get("buffers", ()))
    cache_table = _buffer(raw, "inputs", "cache", 0) if cache_bindings else None
    cache_offsets = ()
    if cache_table is not None:
        abi = cache_table["abi"]
        cache_lanes = int(abi.get("scalar_lane_count", 1))
        cache_dimension = dimension if cache_lanes == 1 else f"(({dimension}) // {cache_lanes})"
        cache_lane = None if cache_lanes == 1 else f"(({dimension}) % {cache_lanes})"
        position = "rotary_token_position"
        cache_offsets = tuple(_owner_local_operand_offset(abi, (position, str(index), cache_dimension), cache_lane)
                              for index in range(2))
    prefill_tile = raw["variant"] in ("sm120_prefill", "bi_v150_prefill")
    return {
        "uses_decode_template": raw["variant"] == "decode" or prefill_tile,
        "prefill_tile": prefill_tile,
        "tree_verify_enabled": bool(raw["parameters"].get("tree_verify_enabled")),
        "packed": packed,
        "trig_coordinate": domain["logical_coordinates"][1] if packed else None,
        "sequence_lengths": _pointer(state[2]),
        "bounded_accurate": bounded_accurate,
        "cache_table": None if cache_table is None else _pointer(cache_table),
        "cache_offsets": cache_offsets,
        "cosine": _pointer(cosine),
        "sine": _pointer(sine),
        "cosine_writer_active": _tensor_output_writer_active(cosine_abi),
        "sine_writer_active": _tensor_output_writer_active(sine["abi"]),
        "local_capacity": domain["capacity"],
        **({"active_elements": _active_prefix_size(cosine_abi, None, scale=lanes)}
           if cosine_abi.get("active_shape_data") else {}),
        "active": domain["active"],
        "local_coordinates": domain["local_coordinates"],
        "logical_coordinates": domain["logical_coordinates"],
        "dimension_coordinate": dimension,
        "cosine_offset": emit_local_scalar_offset(
            cosine_abi, domain["local_coordinates"], lane_coordinate=domain["lane_coordinate"],
        ),
        "sine_offset": _access_in_result_domain(
            sine["abi"], cosine_abi, domain, lane_coordinate=domain["lane_coordinate"],
        ),
        "token_coordinate": domain["logical_coordinates"][0],
        "head_dim": int(attrs["head_dim"]),
        "theta": repr(float(attrs["theta"])),
        "attention_scaling": repr(float(attrs["attention_scaling"])),
        "math_mode": attrs.get("math_mode", "fast"),
        "inverse_frequencies": tuple(repr(float(value)) for value in attrs.get("inverse_frequencies", ())),
        "tile": _bounded_vector_tile(
            raw["parameters"]["elements_per_program"],
            domain["capacity"],
            name="rotary_embedding.elements_per_program",
        ),
    }
