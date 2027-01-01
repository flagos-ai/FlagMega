# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Submit serial, scheduled and host-staged Triton programs."""

from __future__ import annotations

import os
from contextlib import suppress

from flagmega.runtime.backends.triton.staged_launch import _replay_dense_segment
from flagmega.runtime.core.tensor_abi import _torch


def _step_graph_kernel_compatible(self, kernel):
    metadata = kernel.compiled_kernel.metadata
    cooperative = getattr(metadata, "launch_cooperative_grid", False)
    if getattr(metadata, "profile_scratch_size", 0):
        return False
    if getattr(self, "_fixed_graph_stream", None) is not None:
        # The static grid was admitted at prepare, including ordinary
        # launches with a resident TLE barrier. Every invocation uses
        # this same stream and retains the prepared scratch addresses.
        return getattr(metadata, "num_ctas", 1) == 1
    if getattr(self, "_expert_bank", None) is not None:
        return (kernel.contract.requires_grid_wide_sync == cooperative
                and getattr(metadata, "num_ctas", 1) == 1)
    return not kernel.contract.requires_grid_wide_sync and not cooperative and kernel._global_scratch is None

def _launch_prepared(
    self, external_arguments, *, stream=None, dynamic_descriptors=(), runtime_dims=None, kernel_indices=None
):
    if self._prepared is None:
        from flagmega.errors import RuntimeContractError

        raise RuntimeContractError("Artifact must be prepared before launch.")
    # Launched in order on the caller's stream (or the current stream,
    # when `stream` is None -- see PreparedKernel.launch). CUDA/CoreX
    # serializes kernel launches on one stream by construction: by the
    # time a later launch's CTAs start, every earlier launch's CTAs have
    # retired and their global-memory writes (workspace, external
    # buffers) are visible. For the multi-kernel case, this is exactly
    # the cross-CTA visibility guarantee an in-kernel grid barrier would
    # have provided, via a mechanism this backend actually supports
    # (see ITERATION.md Trial 31's hardware-measured validation).
    grids = None
    if runtime_dims:
        dynamic_descriptors = (*dynamic_descriptors, *(runtime_dims[symbol] for symbol in self._runtime_dim_names))
        grids = tuple(resolve(runtime_dims) if resolve else None for resolve in self._runtime_grids)
    if self._program_dag is not None:
        options = {"grids": grids} if grids is not None else {}
        if kernel_indices is not None:
            options["kernel_indices"] = kernel_indices
        self._program_dag.launch(external_arguments, dynamic_descriptors, stream=stream, **options)
        return
    stager = getattr(self, "_cold_stager", None)
    if stager is not None and not _torch().cuda.is_current_stream_capturing():
        active_tokens = None
        if runtime_dims:
            active_tokens = runtime_dims.get("tokens")
            if active_tokens is None and len(runtime_dims) == 1:
                active_tokens = next(iter(runtime_dims.values()))
        elif not self._runtime_dim_names:
            active_tokens = stager.fixed_tokens
        self._launch_cold_staged(
            stager, (*external_arguments, *dynamic_descriptors), stream, grids, active_tokens=active_tokens,
        )
        return
    indices = range(len(self._prepared)) if kernel_indices is None else kernel_indices
    if getattr(self, "_bank_gather_schedule", ()):
        self._launch_prepared_gather(indices, (*external_arguments, *dynamic_descriptors), grids)
        return
    for index in indices:
        prepared = self._prepared[index]
        options = {"grid": grids[index]} if grids is not None and grids[index] is not None else {}
        prepared.launch(*external_arguments, *dynamic_descriptors, stream=stream, **options)

def _launch_prepared_gather(self, indices, arguments, grids):
    from flagmega.runtime.hal import stream_handle

    caller = self._bank_stream
    mode = getattr(self, "_bank_graph_streams", "all")
    if mode != "all" and not _torch().cuda.is_current_stream_capturing():
        mode = "all"
    if mode == "single":
        # The prepared index order is topological, including shared, gather
        # and cold phases. Same-stream submission guarantees their ordering.
        handle = stream_handle(caller)
        for index in indices:
            prepared = self._prepared[index]
            if prepared is not None:
                grid = grids[index] if grids is not None else None
                options = {"grid": grid} if grid is not None else {}
                prepared.launch(*arguments, stream=handle, **options)
        return

    gather = self._bank_gather_stream
    fork_ready, gather_done = self._bank_gather_events
    shared = self._bank_shared_stream
    shared_schedule = self._bank_shared_schedule if mode == "all" else ()
    streams = (caller, gather, shared)
    publishers = getattr(self, "_bank_gather_input_publishers", ())
    for index in indices:
        prepared = self._prepared[index]
        if prepared is None:
            continue
        stream_index, fork, join = self._bank_gather_schedule[index]
        if mode == "gather" and stream_index == 2:
            stream_index = 0
        if shared_schedule:
            fork_shared, join_shared = shared_schedule[index]
            shared_fork, shared_done = self._bank_shared_events
            if fork_shared:
                shared_fork.record(caller)
                shared.wait_event(shared_fork)
            if join_shared:
                shared_done.record(shared)
                caller.wait_event(shared_done)
        if fork:
            fork_ready.record(caller)
            gather.wait_event(fork_ready)
        if join and stream_index == 0:
            gather_done.record(gather)
            caller.wait_event(gather_done)
        grid = grids[index] if grids is not None else None
        options = {"grid": grid} if grid is not None else {}
        prepared.launch(
            *arguments,
            stream=stream_handle(streams[stream_index]), **options,
        )
        if index in publishers:
            ready = self._bank_gather_input_ready
            ready.record(caller)
            gather.wait_event(ready)
        if join and stream_index == 1:
            gather_done.record(gather)
            caller.wait_event(gather_done)

def _launch_cold_staged(self, stager, arguments, stream, grids, *, active_tokens=None):
    active_staging = getattr(self, "_active_cold_staging", None)
    if active_staging is not None:
        stager.rebind_staging(*active_staging)

    def launch(entry, *, cold_count=None, stage_weights=None, stream=stream):
        if isinstance(entry, int):
            grid = grids[entry] if grids is not None else None
            entry = self._prepared[entry]
        else:
            grid = (entry.grid[0], cold_count, entry.grid[2]) if cold_count is not None else None
        options = {"grid": grid} if grid is not None else {}
        if getattr(entry, "_accepts_stage_weights", False):
            entry.launch(*arguments, stage_weights=stage_weights, stream=stream, **options)
        else:
            entry.launch(*arguments, stream=stream, **options)

    compute = self._bank_stream
    schedule = getattr(self, "_bank_gather_schedule", ())
    graphs = self._cold_prefill_graphs(compute, arguments, grids, stream, active_tokens, schedule)
    try:
        warmup_prompt_tokens = getattr(self, "_prefill_clock_tokens", 0)
        if warmup_prompt_tokens:
            stager.begin_prefill(compute, active_tokens, warmup_prompt_tokens=warmup_prompt_tokens)
        else:
            stager.begin_prefill(compute, active_tokens)
        index = 0
        while index < len(self._prepared):
            if index in stager.groups:
                stager.launch(index, compute, launch)
                index += 3 + len(stager.groups[index][2])
                continue
            if graphs is not None:
                end = index + 1
                while end < len(self._prepared) and end not in stager.groups:
                    end += 1
                device = getattr(self, "_device", None)
                replayed = (
                    False
                    if end == index + 1
                    else (
                        _replay_dense_segment(graphs, compute, index, end, launch, device=device)
                        if device is not None
                        else _replay_dense_segment(graphs, compute, index, end, launch)
                    )
                )
                if not replayed:
                    for entry in range(index, end):
                        launch(entry)
                index = end
                continue
            if schedule:
                gather = self._bank_gather_stream
                stream_index, fork, join = schedule[index]
                if fork:
                    gather.wait_stream(compute)
                if join:
                    compute.wait_stream(gather)
                from flagmega.runtime.hal import stream_handle

                launch(index, stream=stream_handle(gather if stream_index == 1 else compute))
            else:
                launch(index)
            index += 1
    except BaseException:
        with suppress(Exception):
            stager.drain_prefill()
        raise
    finally:
        stager.end_prefill()

def _cold_prefill_graphs(self, compute, arguments, grids, stream, active_tokens, schedule):
    from flagmega.runtime.hal import stream_handle

    if (active_tokens is None or compute is None or schedule or stream != stream_handle(compute)
            or os.environ.get("FLAGMEGA_DISABLE_BATCH_LAUNCH") == "1" or not self._step_graph_enabled()):
        return None

    try:
        from triton import knobs
    except ImportError:
        knobs = None
    if knobs is not None:
        hooks = (knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook)
        if any(getattr(hook, "calls", hook) for hook in hooks):
            return None
    torch = _torch()
    if any(not isinstance(value, torch.Tensor) and type(value) not in (bool, int) for value in arguments):
        return None
    cache = self._cold_dense_graphs
    key = (active_tokens, grids, self._step_graph_key(torch, compute, arguments))
    if key not in cache:
        cache[key] = {}
        if len(cache) > 16:
            cache.popitem(last=False)
        # Let each binding run eagerly once before attempting capture.
        return None
    cache.move_to_end(key)
    return cache[key]

