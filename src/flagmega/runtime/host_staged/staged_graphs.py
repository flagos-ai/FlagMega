# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Capture and replay host-staged step graphs."""

import os
from operator import is_

from flagmega.runtime.core.tensor_abi import (
    _torch,
)
from flagmega.runtime.hal import (
    device_graph_cls,
    device_graph_ctx,
    device_namespace,
    is_capturing,
    stream_handle,
)
from flagmega.runtime.memory.host_tables.embeddings import ArtifactHostTokenEmbedding
from flagmega.runtime.memory.host_tables.store import ArtifactHostLookupTable
from flagmega.runtime.offload.bank_capture import bank_submission, replay_cached_bank_graph


class HostStagedGraphs:
    """Capture and replay host-staged step graphs."""

    def _can_use_cuda_graph(self):
        return (
            self._graph_compatible and os.environ.get("FLAGMEGA_DISABLE_CUDA_GRAPH") != "1"
            and os.environ.get("FLAGMEGA_DISABLE_DEVICE_GRAPH") != "1"
            and self._can_capture_backend()
            and self._program_dag is None and not self._needs_device_dptr
            and getattr(self, "_expert_bank", None) is None
            and device_graph_cls(_torch(), self._device) is not None
            and device_graph_ctx(_torch(), self._device) is not None
            and not is_capturing(_torch(), self._device)
        )

    def _clear_cuda_graphs(self):
        if self._cuda_graphs:
            self._graph_stream.synchronize()
            self._cuda_graphs.clear()
        self._seen_cuda_graph_keys.clear()

    def _clear_step_graphs(self):
        super()._clear_step_graphs()
        self._host_step_graphs.clear()

    @staticmethod
    def _ple_buffer_sets(nodes, slow_names):
        slow_buffers = set(slow_names)
        readonly_buffers = set(slow_names)
        for node in nodes:
            if node.op in ("builtin.constant", "tir.constant", "tir.buffer") and not node.inputs:
                readonly_buffers.add(node.id)
            elif node.op in ("tir.buffer_view", "distributed.sharded_view"):
                if any(inp in slow_buffers for inp in node.inputs):
                    slow_buffers.add(node.id)
                if node.inputs and all(inp in readonly_buffers for inp in node.inputs):
                    readonly_buffers.add(node.id)
        slow_calls = {
            node.id for node in nodes
            if node.op not in ("tir.buffer_view", "distributed.sharded_view")
            and any(inp in slow_buffers for inp in node.inputs)
        }
        return slow_calls, readonly_buffers

    @staticmethod
    def _defer_ple_pre_projection(ir_module, specs, first_idx, slow_calls, readonly_buffers):
        from flagmega.runtime.host_staged.decode_entry import bank_graph_split_boundaries

        first_calls = specs[first_idx].get("calls", ())
        if len(first_calls) != 1:
            return None
        call_node = ir_module.node_map.get(first_calls[0])
        if call_node is None or not call_node.inputs or not all(inp in readonly_buffers for inp in call_node.inputs):
            return None
        out_aliases = {call_node.id}
        for node in ir_module.nodes:
            if node.op in ("tir.buffer_view", "distributed.sharded_view") and any(
                inp in out_aliases for inp in node.inputs
            ):
                out_aliases.add(node.id)
        consumer_calls = {
            node.id for node in ir_module.nodes
            if node.op not in ("tir.buffer_view", "distributed.sharded_view")
            and any(inp in out_aliases for inp in node.inputs)
        }
        boundaries = set(bank_graph_split_boundaries(specs))
        for idx in range(first_idx + 1, len(specs)):
            sp = specs[idx]
            if any(call in consumer_calls or call in slow_calls for call in sp.get("calls", ())):
                if idx in boundaries and idx > first_idx + 1:
                    return idx
                return None
        return None

    def _compute_ple_split_index(self):
        """Partition decode kernels into (pre_ple, post_ple) so Layer 0 overlaps PLE I/O."""
        from flagmega.runtime.host_staged.decode_entry import bank_graph_split_boundaries

        self._bank_graph_split_plan = None
        self._fast_stage_indices = ()
        self._slow_stage_indices = ()
        if (os.environ.get("FLAGMEGA_DISABLE_ASYNC_PLE_SPLIT") == "1"
                or not self._staging_cuda or getattr(self, "_expert_bank", None) is None
                or len(self._staged_rows) < 2 or self._prepared is None):
            return
        fast_indices = tuple(
            i for i, (table, _) in enumerate(self._staged_rows)
            if isinstance(table, ArtifactHostTokenEmbedding)
        )
        slow_indices = tuple(
            i for i, (table, _) in enumerate(self._staged_rows)
            if isinstance(table, ArtifactHostLookupTable)
        )
        if not fast_indices or not slow_indices or len(fast_indices) + len(slow_indices) != len(self._staged_rows):
            return
        precomputed_split = self.codegen.get("bank_graph_split_plan")
        if (
            isinstance(precomputed_split, (list, tuple))
            and len(precomputed_split) == 2
            and len(precomputed_split[0]) + len(precomputed_split[1]) == len(self._prepared)
        ):
            self._bank_graph_split_plan = (
                tuple(int(i) for i in precomputed_split[0]),
                tuple(int(i) for i in precomputed_split[1]),
            )
            self._fast_stage_indices = fast_indices
            self._slow_stage_indices = slow_indices
            return
        slow_names = {
            self._function.parameters[self._staged_rows[i][1]["rows_parameter_index"]][0]
            for i in slow_indices
        }
        slow_calls, readonly_buffers = self._ple_buffer_sets(self.ir_module.nodes, slow_names)
        specs = self.codegen.get("kernels") or ()
        if not slow_calls or len(specs) != len(self._prepared):
            return
        boundaries = set(bank_graph_split_boundaries(specs))
        first_idx = None
        for idx, spec in enumerate(specs):
            if any(call in slow_calls for call in spec.get("calls", ())):
                if idx > 0 and idx in boundaries:
                    first_idx = idx
                break
        if first_idx is None:
            return
        consumer_idx = self._defer_ple_pre_projection(
            self.ir_module, specs, first_idx, slow_calls, readonly_buffers,
        )
        if consumer_idx is not None:
            pre_indices = (*range(0, first_idx), *range(first_idx + 1, consumer_idx))
            post_indices = (first_idx, *range(consumer_idx, len(specs)))
        else:
            pre_indices = tuple(range(0, first_idx))
            post_indices = tuple(range(first_idx, len(specs)))
        self._bank_graph_split_plan = (pre_indices, post_indices)
        self._fast_stage_indices = fast_indices
        self._slow_stage_indices = slow_indices

    def _replay_entry(self, key, entry):
        if entry.graph is not None:
            replay_cached_bank_graph(self, key, entry.graph)
        else:
            replay_cached_bank_graph(self, key, entry.pre_graph)
            entry.post_graph.replay()

    def _stage_subset(self, token, state, indices):
        pinned_bytes = state.pinned_bytes
        for i in indices:
            self._staged_rows[i][0].gather_into(token, state.context, pinned_bytes[i])

    def _launch_host_bank_graph(self, input_ids, state, logits, next_token, token, *, capture_graph):
        from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime

        if (capture_graph and self._step_graph_compatible and self._step_graph_enabled()
                and type(self)._launch_external is BaseCallGraphRuntime._launch_external
                and "_launch_external" not in vars(self)):
            with self._bank_lock:
                slot = (id(state), id(input_ids), id(logits), id(next_token), id(state.history), id(state.next_history))
                cached = self._host_step_graphs.get(slot)
                if cached is not None:
                    key, args, guard, references, histories, expected_ptrs = cached
                    entry = self._step_graphs.get(key)
                    current = self._reference_tensors(state)
                    if (entry is not None and state.history is histories[0] and state.next_history is histories[1]
                            and len(current) == len(references) and all(map(is_, current, references))
                            and guard(*args)
                            and all(value.data_ptr() == ptr
                                    for value, ptr in zip(args, expected_ptrs, strict=True))):
                        if entry.pre_graph is not None and entry.post_graph is not None and self._fast_stage_indices:
                            resolved = [
                                (i, *self._staged_rows[i][0].resolve_rows(token, state.context))
                                for i in self._slow_stage_indices
                            ]
                            all_cached = all(hit for _, _, hit in resolved)
                            complete = state.staging_complete
                            if complete is not None and not complete.query():
                                complete.synchronize()
                            if not all_cached:
                                self._stage_subset(token, state, self._fast_stage_indices)
                                with bank_submission(self, None, skip_idle_wait=True):
                                    for i in self._fast_stage_indices:
                                        state.rows[i].copy_(state.pinned_rows[i], non_blocking=True)
                                    replay_cached_bank_graph(self, key, entry.pre_graph)
                                    pinned_bytes = state.pinned_bytes
                                    for i, rows, _ in resolved:
                                        self._staged_rows[i][0].gather_rows_into(
                                            rows, pinned_bytes[i], prefetched=False,
                                        )
                                    try:
                                        for i in self._slow_stage_indices:
                                            state.rows[i].copy_(state.pinned_rows[i], non_blocking=True)
                                    finally:
                                        if complete is not None:
                                            complete.record()
                                    entry.post_graph.replay()
                                    version = self._token_version(next_token)
                                    if state.pinned_next_token is not None and version is not None:
                                        state.pinned_next_token.copy_(next_token, non_blocking=True)
                                        state.staged_token = (next_token, next_token.data_ptr(), version)
                                self._host_step_graphs.move_to_end(slot)
                                return
                            self._stage_subset(token, state, self._fast_stage_indices)
                            pinned_bytes = state.pinned_bytes
                            for i, rows, _ in resolved:
                                self._staged_rows[i][0].gather_rows_into(rows, pinned_bytes[i], prefetched=True)
                            with bank_submission(self, None, skip_idle_wait=True):
                                self._copy_rows(state, (state.pinned_rows, complete))
                                self._replay_entry(key, entry)
                                version = self._token_version(next_token)
                                if state.pinned_next_token is not None and version is not None:
                                    state.pinned_next_token.copy_(next_token, non_blocking=True)
                                    state.staged_token = (next_token, next_token.data_ptr(), version)
                            self._host_step_graphs.move_to_end(slot)
                            return
                        staging = self._stage_rows(token, state)
                        with bank_submission(self, None, skip_idle_wait=True):
                            self._copy_rows(state, staging)
                            replay_cached_bank_graph(self, key, entry.graph)
                            version = self._token_version(next_token)
                            if state.pinned_next_token is not None and version is not None:
                                state.pinned_next_token.copy_(next_token, non_blocking=True)
                                state.staged_token = (next_token, next_token.data_ptr(), version)
                        self._host_step_graphs.move_to_end(slot)
                        return
                staging = self._stage_rows(token, state)
                args = self._external_values(self._binding_values(input_ids, state, logits, next_token))
                self._copy_rows(state, staging)
                self._launch_external(args, capture_graph=True)
                torch = _torch()
                key = self._step_graph_key(torch, self._bank_stream, args)
                if key in self._step_graphs and all(type(value) is torch.Tensor for value in args):
                    guard = self._tensor_guard(args)
                    if guard is not None:
                        self._host_step_graphs[slot] = (
                            key, args, guard, state.reference_values, (state.history, state.next_history),
                            tuple(binding[0] for binding in key[1]),
                        )
                        self._host_step_graphs.move_to_end(slot)
                        if len(self._host_step_graphs) > 8:
                            self._host_step_graphs.popitem(last=False)
                return
        staging = self._stage_rows(token, state)
        values = self._binding_values(input_ids, state, logits, next_token)
        self._copy_rows(state, staging)
        self._launch_external(self._external_values(values), capture_graph=capture_graph)

    def _replay_step(self, input_ids, state, logits, next_token, staging) -> bool:
        key = (logits.data_ptr(), tuple(history.data_ptr() for history in state.history))
        cached = self._cuda_graphs.get(key)
        owners = (*self._reference_tensors(state), *state.next_history,
                  state.graph_input_ids, state.graph_next_token)
        pointers = tuple(tensor.data_ptr() for tensor in owners)
        if cached is not None:
            _, _, previous_state, previous_pointers = cached
            if previous_state is not state or previous_pointers != pointers:
                self._graph_stream.synchronize()
                del self._cuda_graphs[key]
                cached = None
        seen_key = (key, pointers)
        if cached is None and seen_key not in self._seen_cuda_graph_keys:
            self._seen_cuda_graph_keys[seen_key] = None
            if len(self._seen_cuda_graph_keys) > 8:
                self._seen_cuda_graph_keys.popitem(last=False)
            return False
        torch = _torch()
        namespace = device_namespace(torch, self._device)
        if self._graph_stream is None:
            self._graph_stream = namespace.Stream(device=self._device)
        stream = self._graph_stream
        caller = namespace.current_stream(device=self._device)
        stream.wait_stream(caller)
        with namespace.stream(stream):
            self._copy_rows(state, staging)
            state.graph_input_ids.copy_(input_ids, non_blocking=True)
        if cached is None:
            stream.synchronize()
            for kernel in getattr(self, "_prepared", ()):
                inner = getattr(kernel, "prepared", kernel)
                if getattr(inner, "_global_scratch", None) is not None:
                    inner._scratch_stream = None
            values = self._binding_values(state.graph_input_ids, state, logits, state.graph_next_token)
            graph_type = device_graph_cls(torch, self._device)
            capture = device_graph_ctx(torch, self._device)
            try:
                # Keep the stream selected even if the capture context raises
                # during entry or cleanup.
                with namespace.stream(stream):
                    graph = graph_type()
                    self._capturing_managed_step_graph = True
                    try:
                        with capture(graph, stream=stream):
                            self._launch_bound_eager(values, stream=stream_handle(stream))
                    finally:
                        self._capturing_managed_step_graph = False
            except RuntimeError as error:
                if str(self._device).partition(":")[0] != "npu" or "capture" not in str(error).lower():
                    raise
                # A failed capture has not replayed the step. Fall back only
                # after confirming that the capture stream can be used again.
                with namespace.stream(stream):
                    if namespace.is_current_stream_capturing():
                        raise
                    stream.synchronize()
                self._graph_compatible = False
                self._clear_cuda_graphs()
                return False
            graph.flagmega_frame = getattr(self, "_cpp_captured_frame", None)
            self._cpp_captured_frame = None
            self._cuda_graphs[key] = (graph, values, state, pointers)
            del self._seen_cuda_graph_keys[seen_key]
        else:
            graph = cached[0]
        self._cuda_graphs.move_to_end(key)
        if len(self._cuda_graphs) > 8:
            stream.synchronize()
            self._cuda_graphs.popitem(last=False)
        with namespace.stream(stream):
            graph.replay()
            if next_token.data_ptr() != state.graph_next_token.data_ptr():
                next_token.copy_(state.graph_next_token, non_blocking=True)
        caller.wait_stream(stream)
        return True
