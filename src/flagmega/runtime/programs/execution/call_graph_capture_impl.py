# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Manage graph keys, capture and replay for prepared call graphs."""

from __future__ import annotations

import os
import weakref
from contextlib import nullcontext

from flagmega.runtime.core.tensor_abi import _torch
from flagmega.runtime.hal import (
    device_graph_cls,
    device_graph_ctx,
    device_namespace,
    stream_handle,
    synchronize_device,
    torch_stream,
)
from flagmega.runtime.programs.execution.call_graph_capture import _CapturedCallGraph


def _tensor_weakrefs(tensors):
    refs = []
    for value in tensors:
        try:
            refs.append(weakref.ref(value))
        except TypeError:
            return None
    return tuple(refs)


class CallGraphCapture:
    """Manage graph keys, capture and replay for prepared call graphs."""

    def _capture_hal(self):
        device = getattr(self, "_device", None)
        kind = getattr(device, "type", None)
        if kind is None:
            kind = "cuda" if device is None else str(device).partition(":")[0]
        hal = getattr(self, "hal", None)
        if hal is not None and getattr(hal, "device_type", None) == kind:
            return hal
        return None

    def _capture_primitives(self, torch):
        hal = self._capture_hal()
        if hal is not None:
            return hal.device_namespace(torch), hal.graph_cls(torch), hal.graph_ctx(torch)
        device = getattr(self, "_device", None)
        return device_namespace(torch, device), device_graph_cls(torch, device), device_graph_ctx(torch, device)

    def _stream_handle(self, stream) -> int:
        hal = self._capture_hal()
        return hal.stream_handle(stream) if hal is not None else stream_handle(stream)

    def _is_capturing(self, torch, namespace) -> bool:
        device = getattr(self, "_device", None)
        hal = self._capture_hal()
        if hal is not None:
            return hal.is_capturing(torch, device)
        check = None if namespace is None else getattr(namespace, "is_current_stream_capturing", None)
        if check is None:
            return False
        if device is None:
            return bool(check())
        with namespace.device(device):
            return bool(check())

    def _step_graph_enabled(self):
        if (os.environ.get("FLAGMEGA_DISABLE_DEVICE_GRAPH") == "1"
                or os.environ.get("FLAGMEGA_DISABLE_CUDA_GRAPH") == "1"):
            return False
        return self._can_capture_backend()

    def _workspace_capture_guard(self):
        extension = getattr(self, "_execution_extension", None)
        return nullcontext() if extension is None else extension.capture_guard(self)

    def _step_graph_capture_context(self):
        """Backend-specific context active while recording a managed step graph."""
        return nullcontext()

    def _bind_captured_step_graph(self, graph, bindings, stream) -> _CapturedCallGraph:
        """Package a newly captured step graph with any backend-owned resources."""
        return _CapturedCallGraph(graph, bindings, stream)

    def _retire_step_graph(self, entry: _CapturedCallGraph, *, synchronized: bool = False) -> None:
        """Release backend-owned resources attached to an evicted or cleared step graph."""
        del entry, synchronized

    def _clear_step_graphs(self):
        if not hasattr(self, "_step_graph_lock"):
            return
        extension = getattr(self, "_execution_extension", None)
        lock = self._step_graph_lock if extension is None else extension.graph_lock(self)
        with lock:
            if self._step_graphs:
                if extension is None or not extension.sync_before_clear_graphs(self):
                    torch = _torch()
                    namespace, _, _ = self._capture_primitives(torch)
                    if namespace is not None:
                        namespace.synchronize(self._device)
                    else:
                        synchronize_device(torch, self._device)
                evicted = tuple(self._step_graphs.values())
                self._step_graphs.clear()
                for entry in evicted:
                    self._retire_step_graph(entry, synchronized=True)
            self._seen_step_graph_keys.clear()
            self._step_graph_last_stream = None

    def _replay_step_graph(self, arguments, stream) -> bool:
        if not self._step_graph_enabled():
            return False
        torch = _torch()
        namespace, graph_cls, graph_ctx = self._capture_primitives(torch)
        if namespace is None or graph_cls is None or graph_ctx is None:
            return False
        with namespace.device(self._device):
            hal = self._capture_hal()
            caller = (hal.wrap_stream(torch, self._device, stream) if hal is not None
                      else torch_stream(namespace, self._device, stream))
            with namespace.stream(caller):
                if self._is_capturing(torch, namespace):
                    return False
            self._require_prepared()
            self._validate_external_arguments(arguments)
            caller_handle = self._stream_handle(caller)
            key = (caller_handle, tuple(
                (value.data_ptr(), value.dtype, tuple(value.shape), tuple(value.stride()))
                if isinstance(value, torch.Tensor) else (type(value), repr(value))
                for value in arguments
            ))
            with self._step_graph_lock:
                previous = self._step_graph_last_stream
                if previous is not None and caller_handle != self._stream_handle(previous):
                    # Both graphs can reuse this instance's mutable lifetime
                    # pools. Order replay across streams before rebinding.
                    caller.wait_stream(previous)
                cached = self._step_graphs.get(key)
                if cached is None:
                    tensors = tuple(value for value in arguments if isinstance(value, torch.Tensor))
                    seen_refs = self._seen_step_graph_keys.get(key)
                    stable = (
                        seen_refs is not None
                        and len(seen_refs) == len(tensors)
                        and all(ref() is value for ref, value in zip(seen_refs, tensors, strict=True))
                    )
                    if not stable:
                        self._enqueue_external(arguments, stream=caller_handle)
                        self._step_graph_last_stream = caller
                        refs = _tensor_weakrefs(tensors)
                        if refs is not None:
                            self._seen_step_graph_keys[key] = refs
                            self._seen_step_graph_keys.move_to_end(key)
                            if len(self._seen_step_graph_keys) > 8:
                                self._seen_step_graph_keys.popitem(last=False)
                        return True
                    if self._step_graph_stream is None:
                        self._step_graph_stream = self._fixed_graph_stream or namespace.Stream(device=self._device)
                    capture = self._step_graph_stream
                    capture_handle = self._stream_handle(capture)
                    with namespace.stream(caller):
                        descriptors = self._materialize_dynamic_tensor_descriptors(arguments)
                    if capture_handle != caller_handle:
                        capture.wait_stream(caller)
                    graph = graph_cls()
                    pool = self._graph_pool
                    capture_options = {} if pool is None else {"pool": pool}
                    if self._device.startswith("cuda"):
                        capture_options["capture_error_mode"] = "thread_local"
                    with (
                        self._workspace_capture_guard(),
                        self._step_graph_capture_context(),
                        graph_ctx(graph, stream=capture, **capture_options),
                    ):
                        self._enqueue_external(arguments, stream=capture_handle, dynamic_descriptors=descriptors)
                    # Each graph owns its descriptor addresses even when another
                    # binding replaces the corresponding descriptor cache entries.
                    self._step_graphs[key] = self._bind_captured_step_graph(
                        graph, (*arguments, *descriptors), caller,
                    )
                    del self._seen_step_graph_keys[key]
                else:
                    graph = cached.graph
                self._step_graphs.move_to_end(key)
                if len(self._step_graphs) > 8:
                    # Cached addresses must stay alive until their final replay completes.
                    _, evicted = self._step_graphs.popitem(last=False)
                    evicted.stream.synchronize()
                    self._retire_step_graph(evicted, synchronized=True)
                with namespace.stream(caller):
                    graph.replay()
                self.graph_replay_count += 1
                self._step_graph_last_stream = caller
            return True
