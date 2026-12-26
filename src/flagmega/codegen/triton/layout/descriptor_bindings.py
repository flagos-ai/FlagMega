# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton descriptor bindings."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.codegen.triton.descriptors.descriptor_abi import device_descriptor_request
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
