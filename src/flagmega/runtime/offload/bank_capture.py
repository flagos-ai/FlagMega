# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Managed CUDA/device graph capture and submission for mapped expert-bank runtimes."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

from flagmega.errors import RuntimeContractError
from flagmega.runtime.core.tensor_abi import _torch
from flagmega.runtime.hal import device_context, device_namespace, is_capturing, stream_handle, torch_stream
from flagmega.runtime.programs.execution.call_graph_capture import _CapturedCallGraph


class _ExpertBankCapture:
    """A CUDA graph whose address lifetime is subordinate to its bank context."""

    def __init__(self, owner, graph, arguments):
        self._owner = owner
        self._graph = graph
        self._arguments = arguments

    def replay(self, *, stream=None):
        owner = self._owner
        with owner._bank_lock:
            if self._graph is None:
                raise RuntimeContractError("Expert bank capture is closed.")
            with bank_submission(owner, stream):
                self._graph.replay()

    def _reset(self):
        self._graph.reset()
        self._graph = None
        self._arguments = ()

    def close(self):
        with self._owner._bank_lock:
            if self._graph is None:
                return
            self._owner._bank_stream.synchronize()
            self._reset()
            self._owner._bank_capture = None


@contextmanager
def bank_submission(runtime, stream, *, skip_idle_wait=False):
    torch = _torch()
    namespace = device_namespace(torch, runtime._device)
    stream = torch_stream(namespace, runtime._device, stream)
    if str(stream.device) != runtime._device:
        raise RuntimeContractError("Expert bank stream must be on the prepared device.")
    with namespace.stream(stream):
        if is_capturing(torch, runtime._device):
            raise RuntimeContractError("Use capture_expert_bank for capture of mapped expert roots.")
        join = stream_handle(stream) != stream_handle(runtime._bank_stream)
        if join and (not skip_idle_wait or not stream.query()):
            runtime._bank_stream.wait_stream(stream)
        try:
            step_context = getattr(runtime, "_bank_step_context", nullcontext)
            with namespace.stream(runtime._bank_stream), step_context():
                yield
        finally:
            if join:
                stream.wait_stream(runtime._bank_stream)


def enqueue_bank_eager(runtime, arguments):
    torch = _torch()
    # Keep rebound caller buffers live through work on the bank stream.
    for value in arguments:
        if isinstance(value, torch.Tensor):
            value.record_stream(runtime._bank_stream)
    runtime._enqueue_external(arguments, stream=stream_handle(runtime._bank_stream))


def bank_graph_key(runtime, torch, stream, arguments):
    tensors = runtime._step_graph_key(torch, stream, arguments)
    if getattr(runtime, "_runtime_dim_names", None):
        active = runtime._runtime_dims_for_arguments(arguments)
        return tuple(active.items()), tensors
    return tensors


def bank_graph_capacity(runtime):
    bounds = getattr(runtime, "runtime_binding", {}).get("dim_bounds", {}).get("tokens")
    return max(8, 2 * (bounds[1] - bounds[0] + 1)) if bounds else 8


def replay_cached_bank_graph(runtime, key, graph):
    runtime._step_graphs.move_to_end(key)
    if len(runtime._step_graphs) > bank_graph_capacity(runtime):
        runtime._bank_stream.synchronize()
        runtime._step_graphs.popitem(last=False)
    graph.replay()


def replay_bank_graph_entry(runtime, key, entry):
    if getattr(runtime, "_runtime_dim_names", None):
        runtime._sync_function_offset_tables(dict(key[0]))
    if entry.graph is not None:
        replay_cached_bank_graph(runtime, key, entry.graph)
    else:
        replay_cached_bank_graph(runtime, key, entry.pre_graph)
        entry.post_graph.replay()
    runtime.graph_replay_count += 1


def replay_bank_step_graph(runtime, arguments) -> bool:
    if not runtime._step_graph_enabled():
        return False
    torch = _torch()
    _, graph_cls, graph_ctx = runtime._capture_primitives(torch)
    if graph_cls is None or graph_ctx is None:
        return False
    stream = runtime._bank_stream
    handle = runtime._stream_handle(stream)
    key = bank_graph_key(runtime, torch, stream, arguments)
    cached = runtime._step_graphs.get(key)
    if cached is None:
        if key not in runtime._seen_step_graph_keys:
            enqueue_bank_eager(runtime, arguments)
            runtime._seen_step_graph_keys[key] = None
            if len(runtime._seen_step_graph_keys) > bank_graph_capacity(runtime):
                runtime._seen_step_graph_keys.popitem(last=False)
            return True
        if getattr(runtime, "_runtime_dim_names", None):
            runtime._sync_function_offset_tables(dict(key[0]))
        descriptors = runtime._materialize_dynamic_tensor_descriptors(arguments)
        pool = getattr(runtime, "_graph_pool", None)
        capture_options = {} if pool is None else {"pool": pool}
        split_plan = getattr(runtime, "_bank_graph_split_plan", None)
        native = getattr(runtime, "_bank_native_graphs", False)
        if split_plan is not None:
            pre_indices, post_indices = split_plan
            pre_graph = graph_cls()
            with runtime._workspace_capture_guard(), graph_ctx(pre_graph, stream=stream, **capture_options):
                runtime._enqueue_external(
                    arguments, stream=handle, dynamic_descriptors=descriptors,
                    kernel_indices=pre_indices,
                )
            post_graph = graph_cls()
            with runtime._workspace_capture_guard(), graph_ctx(post_graph, stream=stream, **capture_options):
                runtime._enqueue_external(
                    arguments, stream=handle, dynamic_descriptors=descriptors,
                    kernel_indices=post_indices,
                )
            graph = None
        else:
            keep_graph = native or getattr(runtime, "_keep_captured_graph", False)
            graph = graph_cls(keep_graph=True) if keep_graph else graph_cls()
            with runtime._workspace_capture_guard(), graph_ctx(graph, stream=stream, **capture_options):
                runtime._enqueue_external(arguments, stream=handle, dynamic_descriptors=descriptors)
            if native:
                graph = _instantiate_bank_graph(runtime, graph)
            pre_graph = post_graph = None
        entry = _CapturedCallGraph(
            graph, (*arguments, *descriptors), stream, pre_graph=pre_graph, post_graph=post_graph,
            native_graph=graph if graph is not None and native else None,
        )
        runtime._step_graphs[key] = entry
        del runtime._seen_step_graph_keys[key]
    else:
        entry = cached
    replay_bank_graph_entry(runtime, key, entry)
    return True


def prebound_bank_graph(runtime, arguments, stream):
    if (getattr(runtime, "_bank_lock", None) is None or runtime._bank_stream is not stream
            or not runtime._step_graph_compatible):
        return None
    with runtime._bank_lock:
        key = bank_graph_key(runtime, _torch(), stream, arguments)
        return key if key in runtime._step_graphs else None


def replay_prebound_bank_graph(runtime, key):
    with runtime._bank_lock:
        entry = runtime._step_graphs.get(key)
        if entry is None or not runtime._step_graph_enabled():
            return False
        torch = _torch()
        namespace, _, _ = runtime._capture_primitives(torch)
        if runtime._is_capturing(torch, namespace):
            raise RuntimeContractError("Use capture_expert_bank for capture of mapped expert roots.")
        step_context = getattr(runtime, "_bank_step_context", nullcontext)
        with step_context():
            replay_bank_graph_entry(runtime, key, entry)
        return True


@contextmanager
def prebound_native_verify_graph(runtime, key):
    """Borrow the executable of a captured single-graph verification."""
    with runtime._bank_lock:
        entry = runtime._step_graphs.get(key)
        torch = _torch()
        namespace, _, _ = runtime._capture_primitives(torch)
        if (entry is None or entry.graph is None or not runtime._step_graph_enabled()
                or runtime._is_capturing(torch, namespace)):
            yield None
            return
        if entry.native_graph is None:
            entry = entry._replace(native_graph=_instantiate_bank_graph(runtime, entry.graph))
            runtime._step_graphs[key] = entry
        runtime._sync_function_offset_tables(dict(key[0]))
        runtime._step_graphs.move_to_end(key)
        yield entry.native_graph


def _instantiate_bank_graph(runtime, graph):
    from flagmega.runtime.hal.nvidia.async_submit import cuda_async_submit

    with device_context(_torch(), runtime._device):
        return cuda_async_submit().instantiate(graph, stream=stream_handle(runtime._bank_stream))


def capture_expert_bank(runtime, *external_arguments):
    """Capture a prepared bank invocation and retain all referenced addresses."""
    if getattr(runtime, "_expert_bank", None) is None:
        raise RuntimeContractError("Managed expert bank capture requires an expert bank artifact.")
    with runtime._bank_lock:
        runtime._require_prepared()
        if runtime._bank_capture is not None:
            raise RuntimeContractError("Close the current expert bank capture before capturing again.")
        args = tuple(external_arguments)
        runtime._validate_external_arguments(args)
        torch = _torch()
        namespace, graph_cls, graph_ctx = runtime._capture_primitives(torch)
        if namespace is None or graph_cls is None or graph_ctx is None:
            raise RuntimeContractError(f"Device {runtime._device!r} does not support graph capture.")
        with namespace.device(runtime._device):
            if runtime._is_capturing(torch, namespace):
                raise RuntimeContractError("Expert bank capture requires an independent device graph.")
            graph = graph_cls()
            with runtime._workspace_capture_guard(), graph_ctx(graph, stream=runtime._bank_stream):
                runtime._enqueue_external(args, stream=runtime._stream_handle(runtime._bank_stream))
        runtime._bank_capture = _ExpertBankCapture(runtime, graph, args)
        return runtime._bank_capture


__all__ = [
    "_ExpertBankCapture",
    "bank_graph_capacity",
    "bank_graph_key",
    "bank_submission",
    "capture_expert_bank",
    "enqueue_bank_eager",
    "prebound_bank_graph",
    "prebound_native_verify_graph",
    "replay_bank_graph_entry",
    "replay_bank_step_graph",
    "replay_cached_bank_graph",
    "replay_prebound_bank_graph",
]
