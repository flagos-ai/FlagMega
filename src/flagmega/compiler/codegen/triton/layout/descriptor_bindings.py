# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton descriptor bindings."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.abi.memory.descriptor_resources import _DTYPE_ITEM_SIZES
from flagmega.errors import CodegenError


def _bind_host_tensor_descriptor_parameters(call: dict[str, object]) -> None:
    """Add descriptor formals to one reusable kernel wrapper ABI.

    Family encoders describe descriptor geometry relative to their local
    function binding.  Package expansion later resolves each formal source to
    the root storage of a concrete call instance.  Keeping the two steps
    separate lets one reusable device function receive different descriptors
    at each call site without cloning its generated kernel body.
    """

    raw = call.get("host_tensor_descriptor_requests", ())
    if not isinstance(raw, (tuple, list)):
        raise CodegenError(
            "TIR call host_tensor_descriptor_requests must be a sequence."
        )
    requests = tuple(raw)
    # Packed coordinate renderers access a complete, fixed lane axis. That
    # proof permits backing-resource rebasing without changing zero padding
    # on the (possibly ragged) outer N/K axes. Logical descriptor renderers
    # retain their bounds and only participate in exact-view interning.
    if requests and "descriptor_offsets" in call:
        for request in requests:
            entries = request["entries"] if request["kind"] == "table" else (request,)
            if any(
                int(entry["strides"][-1]) != 1
                or int(entry["shape"][-1]) != int(request["block_shape"][-1])
                for entry in entries
            ):
                raise CodegenError("Packed descriptor rebasing requires a complete stride-one lane axis.")
        requests = tuple({**request, "rebase_axis": -1} for request in requests)
        if len(requests) == 1:
            call["descriptor_offsets"] = (
                *call["descriptor_offsets"][:-1],
                f"({call['descriptor_offsets'][-1]} + {requests[0]['parameter']}__origin_elements)",
            )
    if call.get("transfer_pipeline") is not None:
        requests = tuple(device_descriptor_request(request, call["shared_workspaces"])
                         for request in requests)
    call["descriptor_storage"] = (
        "device" if requests and all(
            request.get("storage") == "device" or request["kind"] == "table"
            for request in requests
        ) else "kernel_parameter"
    )
    parameters: list[str] = []
    for request in requests:
        if not isinstance(request, Mapping):
            raise CodegenError(
                "TIR host tensor descriptor requests must be mappings."
            )
        parameter = str(request.get("parameter", ""))
        source = str(request.get("source", ""))
        if not parameter or not source or parameter in parameters:
            raise CodegenError(
                "TIR host tensor descriptor requests require unique non-empty "
                "parameter names and non-empty sources."
            )
        if parameter in call["arguments"]:
            raise CodegenError(
                f"TIR host tensor descriptor parameter {parameter!r} conflicts "
                "with a pointer argument."
            )
        parameters.append(parameter)
        if request.get("rebase_axis") is not None:
            parameters.append(f"{parameter}__origin_elements")
    call["host_tensor_descriptor_requests"] = requests
    call["descriptor_parameters"] = tuple(parameters)
    call["arguments"] = [*call["arguments"], *parameters]
    call["signature"] = ", ".join(call["arguments"])


def device_descriptor_request(request, workspaces):
    """Keep the source view intact; encode a map matching the typed Shared tile.

    Passing a tensor map by value makes its parameter-space address an SSA
    value spanning the entry dispatcher loop. Many reusable calls then keep
    all of those addresses live. A device handle is an ordinary pointer kernel
    argument that can be loaded at its call site without cloning the callee.

    `kind` still describes coordinate semantics: single maps use global
    coordinates; owner tables rebase them. `storage` describes only the ABI.
    """
    block_shape = tuple(int(value) for value in request["block_shape"])
    item_size = _DTYPE_ITEM_SIZES[str(request["dtype"])]
    encodings = set()
    for workspace in workspaces:
        shared_shape = tuple(int(value) for value in workspace["shape"])
        # R7 two-row destination packs both 2720-byte rows into the front
        # of a 5632-byte slot through an aliasing reshape. The remaining
        # 192 bytes belong to slot alignment, outside the logical TMA box.
        padded_iq4 = request["dtype"] == "uint8" and (shared_shape[1:], block_shape) in (
            ((1, 592, 16), (1, 578, 16)),
            ((1, 176, 16), (1, 170, 16)),
            ((2, 176, 16), (2, 170, 16)),
            ((4, 176, 16), (4, 170, 16)),
            ((8, 176, 16), (8, 170, 16)),
        )
        if shared_shape[1:] != block_shape and not padded_iq4:
            continue
        width = 0
        if workspace["matrix_compatible"] and prod(shared_shape[:-1]) >= 8:
            contiguous_bytes = shared_shape[-1] * item_size
            width = next((value for value in (128, 64, 32)
                          if contiguous_bytes % value == 0), 0)
        encodings.add(width)
    if len(encodings) != 1:
        raise CodegenError(
            f"Descriptor {request['parameter']!r} must match one typed Shared "
            f"encoding, found {sorted(encodings)} for tile {block_shape}."
        )
    width, = encodings
    # Mirror getTMABlockShape: hardware boxes are at most 256 per dimension;
    # the contiguous box dimension matches the NVMMA swizzle width. TLE emits
    # multiple TMA instructions for a logical tile larger than its box.
    box_shape = tuple(min(value, 256) for value in block_shape)
    if width:
        box_shape = (*box_shape[:-1], width // item_size)
    if request["kind"] == "table":
        return {**request, "block_shape": box_shape, "swizzle_mode": {0: 0, 32: 1, 64: 2, 128: 3}[width]}
    return {
        **request, "storage": "device", "box_shape": box_shape,
        "swizzle_mode": {0: 0, 32: 1, 64: 2, 128: 3}[width],
    }
