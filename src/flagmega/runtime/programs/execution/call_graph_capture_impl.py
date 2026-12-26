# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Manage graph keys, capture and replay for prepared call graphs."""

from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext

from flagmega.errors import RuntimeContractError
from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify
from flagmega.runtime.entries.tensor_abi import _torch
from flagmega.runtime.programs.execution.call_graph_capture import _CapturedCallGraph, _ExpertBankCapture


class CallGraphCapture:
    """Manage graph keys, capture and replay for prepared call graphs."""

    def _step_graph_enabled(self):
        return os.environ.get("FLAGMEGA_DISABLE_CUDA_GRAPH") != "1" and self._can_capture_backend()

    def _bank_graph_key(self, torch, stream, arguments):
        tensors = self._step_graph_key(torch, stream, arguments)
        if getattr(self, "_runtime_dim_names", None):
            active = self._runtime_dims_for_arguments(arguments)
            return tuple(active.items()), tensors
        return tensors

    def _bank_graph_capacity(self):
        bounds = getattr(self, "runtime_binding", {}).get("dim_bounds", {}).get("tokens")
        return max(8, 2 * (bounds[1] - bounds[0] + 1)) if bounds else 8

    def _workspace_capture_guard(self):
        tail_borrow = getattr(self, "_tail_borrow", None)
        return nullcontext() if tail_borrow is None else tail_borrow.workspace_capture_guard()

    def _replay_bank_step_graph(self, arguments) -> bool:
        if not self._step_graph_enabled():
            return False
        torch = _torch()
        stream = self._bank_stream
        key = self._bank_graph_key(torch, stream, arguments)
        cached = self._step_graphs.get(key)
        if cached is None:
            if key not in self._seen_step_graph_keys:
                self._enqueue_bank_eager(arguments)
                self._seen_step_graph_keys[key] = None
                if len(self._seen_step_graph_keys) > self._bank_graph_capacity():
                    self._seen_step_graph_keys.popitem(last=False)
                return True
            if getattr(self, "_runtime_dim_names", None):
                self._sync_function_offset_tables(dict(key[0]))
            descriptors = self._materialize_dynamic_tensor_descriptors(arguments)
            pool = getattr(self, "_graph_pool", None)
            capture_options = {} if pool is None else {"pool": pool}
            split_plan = getattr(self, "_bank_graph_split_plan", None)
            if split_plan is not None:
                pre_indices, post_indices = split_plan
                pre_graph = torch.cuda.CUDAGraph()
                with self._workspace_capture_guard(), torch.cuda.graph(pre_graph, stream=stream, **capture_options):
                    self._enqueue_external(
                        arguments, stream=stream.cuda_stream, dynamic_descriptors=descriptors,
                        kernel_indices=pre_indices,
                    )
                post_graph = torch.cuda.CUDAGraph()
                with self._workspace_capture_guard(), torch.cuda.graph(post_graph, stream=stream, **capture_options):
                    self._enqueue_external(
                        arguments, stream=stream.cuda_stream, dynamic_descriptors=descriptors,
                        kernel_indices=post_indices,
                    )
                graph = None
            else:
                native_verify = is_transactional_verify(getattr(getattr(self, "ir_module", None), "metadata", {}))
                graph = torch.cuda.CUDAGraph(keep_graph=True) if native_verify else torch.cuda.CUDAGraph()
                with self._workspace_capture_guard(), torch.cuda.graph(graph, stream=stream, **capture_options):
                    self._enqueue_external(arguments, stream=stream.cuda_stream, dynamic_descriptors=descriptors)
                pre_graph = post_graph = None
            entry = _CapturedCallGraph(
                graph, (*arguments, *descriptors), stream, pre_graph=pre_graph, post_graph=post_graph,
            )
            self._step_graphs[key] = entry
            del self._seen_step_graph_keys[key]
        else:
            entry = cached
        self._replay_bank_graph_entry(key, entry)
        return True

    def _replay_bank_graph_entry(self, key, entry):
        if getattr(self, "_runtime_dim_names", None):
            self._sync_function_offset_tables(dict(key[0]))
        if entry.graph is not None:
            self._replay_cached_bank_graph(key, entry.graph)
        else:
            self._replay_cached_bank_graph(key, entry.pre_graph)
            entry.post_graph.replay()
        self.graph_replay_count += 1

    def _prebound_bank_graph(self, arguments, stream):
        # Transactional verification stages its inputs on the fixed bank stream.
        if (getattr(self, "_bank_lock", None) is None or self._bank_stream is not stream
                or not self._step_graph_compatible):
            return None
        with self._bank_lock:
            key = self._bank_graph_key(_torch(), stream, arguments)
            return key if key in self._step_graphs else None

    def _replay_prebound_bank_graph(self, key):
        with self._bank_lock:
            entry = self._step_graphs.get(key)
            if entry is None or not self._step_graph_enabled():
                return False
            if _torch().cuda.is_current_stream_capturing():
                raise RuntimeContractError("Use capture_expert_bank for capture of mapped expert roots.")
            with self._bank_step_context():
                self._replay_bank_graph_entry(key, entry)
            return True

    @contextmanager
    def _prebound_native_verify_graph(self, key):
        """Borrow the executable of a captured single-graph verification."""
        with self._bank_lock:
            entry = self._step_graphs.get(key)
            if (entry is None or entry.graph is None or not self._step_graph_enabled()
                    or _torch().cuda.is_current_stream_capturing()):
                yield None
                return
            if entry.native_graph is None:
                from flagmega.runtime.hal.nvidia.async_submit import cuda_async_submit

                entry = entry._replace(native_graph=cuda_async_submit().instantiate(entry.graph))
                self._step_graphs[key] = entry
            self._sync_function_offset_tables(dict(key[0]))
            self._step_graphs.move_to_end(key)
            yield entry.native_graph

    def _replay_cached_bank_graph(self, key, graph):
        self._step_graphs.move_to_end(key)
        if len(self._step_graphs) > self._bank_graph_capacity():
            self._bank_stream.synchronize()
            self._step_graphs.popitem(last=False)
        graph.replay()

    def _clear_step_graphs(self):
        if not hasattr(self, "_step_graph_lock"):
            return
        bank_lock = getattr(self, "_bank_lock", None)
        with bank_lock if bank_lock is not None else self._step_graph_lock:
            if self._step_graphs:
                if bank_lock is not None:
                    self._bank_stream.synchronize()
                else:
                    _torch().cuda.synchronize(self._device)
                self._step_graphs.clear()
            self._seen_step_graph_keys.clear()
            self._step_graph_last_stream = None

    def _replay_step_graph(self, arguments, stream) -> bool:
        if os.environ.get("FLAGMEGA_DISABLE_CUDA_GRAPH") == "1" or not self._can_capture_backend():
            return False
        torch = _torch()
        with torch.cuda.device(self._device):
            caller = torch.cuda.current_stream(self._device) if stream is None else stream
            if not isinstance(caller, torch.cuda.Stream):
                caller = torch.cuda.ExternalStream(caller, device=self._device)
            with torch.cuda.stream(caller):
                if torch.cuda.is_current_stream_capturing():
                    return False
            self._require_prepared()
            self._validate_external_arguments(arguments)
            key = (caller.cuda_stream, tuple(
                (value.data_ptr(), value.dtype, tuple(value.shape), tuple(value.stride()))
                if isinstance(value, torch.Tensor) else (type(value), repr(value))
                for value in arguments
            ))
            with self._step_graph_lock:
                previous = self._step_graph_last_stream
                if previous is not None and caller.cuda_stream != previous.cuda_stream:
                    # Both graphs can reuse this instance's mutable lifetime
                    # pools. Order replay across streams before rebinding.
                    caller.wait_stream(previous)
                cached = self._step_graphs.get(key)
                if cached is None:
                    if key not in self._seen_step_graph_keys:
                        self._enqueue_external(arguments, stream=caller.cuda_stream)
                        self._step_graph_last_stream = caller
                        self._seen_step_graph_keys[key] = None
                        if len(self._seen_step_graph_keys) > 8:
                            self._seen_step_graph_keys.popitem(last=False)
                        return True
                    if self._step_graph_stream is None:
                        self._step_graph_stream = self._fixed_graph_stream or torch.cuda.Stream(device=self._device)
                    capture = self._step_graph_stream
                    with torch.cuda.stream(caller):
                        descriptors = self._materialize_dynamic_tensor_descriptors(arguments)
                    if capture.cuda_stream != caller.cuda_stream:
                        capture.wait_stream(caller)
                    graph = torch.cuda.CUDAGraph()
                    pool = self._graph_pool
                    capture_options = {} if pool is None else {"pool": pool}
                    with self._workspace_capture_guard(), torch.cuda.graph(graph, stream=capture, **capture_options):
                        self._enqueue_external(arguments, stream=capture.cuda_stream, dynamic_descriptors=descriptors)
                    # Each graph owns its descriptor addresses even when another
                    # binding replaces the corresponding descriptor cache entries.
                    self._step_graphs[key] = _CapturedCallGraph(graph, (*arguments, *descriptors), caller)
                    del self._seen_step_graph_keys[key]
                else:
                    graph = cached.graph
                self._step_graphs.move_to_end(key)
                if len(self._step_graphs) > 8:
                    # Cached addresses must stay alive until their final replay completes.
                    next(iter(self._step_graphs.values())).stream.synchronize()
                    self._step_graphs.popitem(last=False)
                with torch.cuda.stream(caller):
                    graph.replay()
                self.graph_replay_count += 1
                self._step_graph_last_stream = caller
            return True

    def capture_expert_bank(self, *external_arguments):
        """Capture a prepared bank invocation and retain all referenced addresses."""
        if getattr(self, "_expert_bank", None) is None:
            raise RuntimeContractError("Managed expert bank capture requires an expert bank artifact.")
        with self._bank_lock:
            self._require_prepared()
            if self._bank_capture is not None:
                raise RuntimeContractError("Close the current expert bank capture before capturing again.")
            args = tuple(external_arguments)
            self._validate_external_arguments(args)
            torch = _torch()
            with torch.cuda.device(self._device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeContractError("Expert bank capture requires an independent CUDA graph.")
                graph = torch.cuda.CUDAGraph()
                with self._workspace_capture_guard(), torch.cuda.graph(graph, stream=self._bank_stream):
                    self._enqueue_external(args, stream=self._bank_stream.cuda_stream)
            self._bank_capture = _ExpertBankCapture(self, graph, args)
            return self._bank_capture
