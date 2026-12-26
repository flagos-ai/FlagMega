# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-side CUDA stream and native pointer bindings."""

from contextlib import contextmanager, nullcontext

from flagmega.errors import RuntimeContractError


def _cuda_device_guard(torch, device):
    """Enter a CUDA device context only for a CUDA device.

    The CPU target reuses this adapter with a host device; its launch is a
    plain library call and has no CUDA context to select.
    """
    if torch.device(device).type == "cuda":
        return torch.cuda.device(device)
    return nullcontext()


@contextmanager
def _cpp_program_stream(torch, device, stream):
    """Select the launch stream for capture inspection, then restore the caller.

    ExternalStream wraps an existing handle without allocating a CUDA stream.
    Handle zero needs the existing default stream, not an ExternalStream
    constructor (which may interpret zero as a request for a new stream).
    """
    with torch.cuda.device(device):
        current = torch.cuda.current_stream(device)
        selected = current
        if stream is not None:
            stream_device = getattr(stream, 'device', None)
            if stream_device is not None and torch.device(stream_device) != current.device:
                raise RuntimeContractError('Native program stream belongs to another device.')
            handle = int(getattr(stream, 'cuda_stream', stream))
            if handle != int(current.cuda_stream):
                selected = (torch.cuda.default_stream(device) if handle == 0 else
                            torch.cuda.ExternalStream(handle, device=device))
        with torch.cuda.stream(selected):
            yield selected


def _device_pointer(value: object) -> int:
    pointer = getattr(value, "data_ptr", None)
    if pointer is None:
        raise RuntimeContractError(
            "A C++ package launch argument must be a device tensor; got "
            f"{type(value).__name__}."
        )
    return int(pointer())


