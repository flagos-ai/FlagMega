# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device-agnostic stream selection and native pointer bindings for C++ launches."""

from __future__ import annotations

from contextlib import contextmanager

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal import (
    device_context,
    device_namespace,
    stream_handle,
    torch_stream,
)


def device_guard(torch, device):
    """Enter the owning device context for accelerator launches, or no-op on CPU."""
    return device_context(torch, device)


@contextmanager
def _cpp_program_stream(torch, device, stream):
    """Select the launch stream via DeviceHal for capture inspection, then restore."""
    namespace = device_namespace(torch, device)
    if namespace is None:
        yield stream
        return
    with device_context(torch, device):
        current = namespace.current_stream(device)
        selected = current
        if stream is not None:
            stream_device = getattr(stream, "device", None)
            if stream_device is not None and torch.device(stream_device) != torch.device(current.device):
                raise RuntimeContractError("Native program stream belongs to another device.")
            handle = stream_handle(stream)
            if handle != stream_handle(current):
                selected = (
                    namespace.default_stream(device)
                    if handle == 0
                    else torch_stream(namespace, device, stream)
                )
        with namespace.stream(selected):
            yield selected


def _device_pointer(value: object) -> int:
    pointer = getattr(value, "data_ptr", None)
    if pointer is None:
        raise RuntimeContractError(
            "A C++ package launch argument must be a device tensor; got "
            f"{type(value).__name__}."
        )
    return int(pointer())


@contextmanager
def _managed_cpp_capture_context(runtime):
    previous = getattr(runtime, "_capturing_managed_step_graph", False)
    runtime._capturing_managed_step_graph = True
    runtime._cpp_captured_frame = None
    try:
        yield
    finally:
        runtime._capturing_managed_step_graph = previous


def _bind_cpp_captured_graph(runtime, graph, bindings, stream):
    from flagmega.runtime.programs.execution.call_graph_capture import _CapturedCallGraph

    frame = getattr(runtime, "_cpp_captured_frame", None)
    runtime._cpp_captured_frame = None
    return _CapturedCallGraph(graph, bindings, stream, native_graph=frame)


def _retire_cpp_captured_graph(entry, *, synchronized: bool = False) -> None:
    frame = getattr(entry, "native_graph", None)
    if frame is not None and (frame.pending or frame.captured):
        wait = (lambda: None) if synchronized else entry.stream.synchronize
        frame.complete(wait, graph_released=True)
