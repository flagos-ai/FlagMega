# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Own epoch counters and graph lifetimes for native programs."""

import ctypes
import threading
from contextlib import contextmanager

from flagmega.abi.native.program_abi import (
    ArgSlot,
    PlanResult,
    ProgramRow,
)
from flagmega.errors import RuntimeContractError
from flagmega.runtime.programs.execution.cpp_slots import (
    _epoch_pending_holds,
    _epoch_registry_lock,
    _epoch_scratch_leases,
    _pointer,
    bind_slots,
)


class CounterEpochLaunchError(RuntimeContractError):
    def __init__(self, status, result):
        super().__init__(f'Counter epoch plan stopped at ordinal {result.ordinal}, stage {result.stage}: {status}.')
        self.status, self.ordinal, self.stage, self.submitted = status, result.ordinal, result.stage, result.submitted

class CppCounterEpochFrame:
    """Runtime-owned normal plan, with atomic bind/submission and owned graphs.

    This internal class receives real streams/roots from _CppLaunchMixin. Raw
    native callers and externally created graphs are outside its ownership API.
    A scratch lease never grants concurrent access to shared model state.
    """
    def __init__(self, library, roots, *, device, scratch, scratch_bytes, keepalive):
        plan = library.counter_epoch_plan
        if (plan is None or type(scratch) is not int or type(scratch_bytes) is not int or
                scratch_bytes != plan['frame_nbytes'] or not 0 < scratch <= 2**64 - scratch_bytes or scratch % 4):
            raise RuntimeContractError('Counter epoch frame requires its exact aligned capacity.')
        self.library, self.device = library, device
        self.entries, self.invocations = library.manifest['entries'], library.manifest['invocations']
        self.scratch, self.scratch_bytes = scratch, scratch_bytes
        self.cells = [(ArgSlot * len(self.entries[v['entry_id']]['signature']))() for v in self.invocations]
        self.rows = (ProgramRow * len(self.cells))(*(ProgramRow(v, len(v), 0) for v in self.cells))
        self.result = PlanResult(1, ctypes.sizeof(PlanResult), 0, 0, 0, 0, 0, 0)
        self._lock = threading.Lock()
        self._stream = None
        self.stream = None
        self.pending = self.captured = self.trace_pending = False
        self.poisoned = None
        self.cleanup_failures = []
        self.released = False
        self._graphs = []
        self._capture_in_progress = False
        self.roots = ()
        self.retained = {}
        self._keepalive = tuple(keepalive)
        self._bind(roots)
        with _epoch_registry_lock:
            for frame in list(_epoch_scratch_leases.values()):
                if (
                    frame.device == device
                    and scratch < frame.scratch + frame.scratch_bytes
                    and frame.scratch < scratch + scratch_bytes
                ):
                    raise RuntimeContractError("Counter epoch scratch aliases another prepared frame.")
            _epoch_scratch_leases[id(self)] = self

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeContractError('Counter epoch frame is busy or reentered.')
        try:
            if self.released:
                raise RuntimeContractError('Counter epoch frame has been released.')
            yield
        finally:
            self._lock.release()

    def _healthy(self):
        if self.poisoned is not None:
            raise RuntimeContractError(
                "Failed counter epoch frame is quarantined; prepare a fresh frame."
            ) from self.poisoned

    def _own_stream(self, stream):
        handle = int(stream.cuda_stream)
        if self.stream is not None and self.stream != handle:
            raise RuntimeContractError('Counter epoch frame is bound to one owned stream.')
        if self._stream is None:
            self._stream, self.stream = stream, handle

    def _hold(self):
        with _epoch_registry_lock:
            _epoch_pending_holds[id(self)] = self

    def _drop_hold_if_complete(self):
        if not self.pending and not self._graphs:
            with _epoch_registry_lock:
                _epoch_pending_holds.pop(id(self), None)
            self.retained = {id(v): v for v in self.roots}
            # Preserve poison/type/message/stage, but completed failures must
            # not keep captured callback tensors alive through Python frames.
            errors, seen = [self.poisoned, *(error for _, error in self.cleanup_failures)], set()
            while errors:
                error = errors.pop()
                if error is None or id(error) in seen:
                    continue
                seen.add(id(error))
                error.__traceback__ = None
                errors.extend((error.__cause__, error.__context__))

    def _bind(self, roots):
        self._healthy()
        roots = tuple(roots)
        if self._graphs and (
            len(roots) != len(self.roots) or any(a is not b for a, b in zip(roots, self.roots, strict=True))
        ):
            raise RuntimeContractError("Captured frame roots remain pinned through graph retirement.")
        for root in roots:
            if callable(getattr(root, 'data_ptr', None)):
                address, size = _pointer(root)
                if address < self.scratch + self.scratch_bytes and self.scratch < address + size:
                    raise RuntimeContractError('Counter scratch overlaps a model root.')
        for invocation, cells in zip(self.invocations, self.cells, strict=True):
            bind_slots(invocation['argument_bindings'], roots, self.entries[invocation['entry_id']]['signature'], cells)
        self.roots = roots
        self.retained.update({id(v): v for v in roots})

    def _submit(self):
        self.pending = True
        self._hold()
        try:
            self.library.launch_counter_epoch_plan(self.cells, self.rows, self.result, self.stream,
                device=self.device, scratch=self.scratch, scratch_bytes=self.scratch_bytes)
        except BaseException as error:
            self.poisoned = error
            raise

    def submit(self, roots, stream, *, capturing=False):
        with self._exclusive():
            self._healthy()
            if capturing:
                raise RuntimeContractError(
                    "Use capture_cpp_programs; unmanaged graph capture is unsupported for counter epoch plans."
                )
            self._own_stream(stream)
            self._bind(roots)
            self._submit()

    def capture(self, roots, stream, torch, *, before=None, after=None, keepalive=()):
        """Capture original prefix, complete plan, and feedback on the owned stream.

        Callbacks are trusted runtime integration operations. Their additional
        tensor roots must be retained explicitly; callbacks themselves stay
        alive as well. The plan never exposes its scratch to these operations.
        """
        with self._exclusive():
            self._healthy()
            self._own_stream(stream)
            if self._graphs or self._capture_in_progress:
                raise RuntimeContractError('Retire the existing owned graph before capturing another.')
            if any(callback is not None and not callable(callback) for callback in (before, after)):
                raise RuntimeContractError('Capture prefix/feedback must be callable.')
            self._bind(roots)
            self.library.validate_counter_epoch_plan(self.cells, self.rows, device=self.device,
                scratch=self.scratch, scratch_bytes=self.scratch_bytes)
            keepalive = tuple(keepalive)
            retained = (before, after, *keepalive)
            for value in keepalive:
                if callable(getattr(value, 'data_ptr', None)):
                    address, size = _pointer(value)
                    if address < self.scratch + self.scratch_bytes and self.scratch < address + size:
                        raise RuntimeContractError('Capture feedback root overlaps counter scratch.')
            graph = _CppCounterEpochGraph(self, torch.cuda.CUDAGraph(), retained)
            self._graphs.append(graph)
            self.pending = self.captured = self._capture_in_progress = True
            self._hold()
            try:
                with torch.cuda.graph(graph._graph, stream=stream):
                    if before is not None:
                        before()
                    self._submit()
                    if after is not None:
                        after()
            except BaseException as error:
                self.poisoned = error
                raise
            finally:
                self._capture_in_progress = False
            return graph

    def _quarantine_cleanup_failure(self, error, stage):
        # Cleanup may be retried, but its failure must never reopen submission.
        # Keep the first failure (including its native ordinal/stage) intact.
        if self.poisoned is None:
            self.poisoned = error
        self.cleanup_failures.append((stage, error))
        if hasattr(error, 'add_note'):
            error.add_note(f'Counter epoch {stage} failed; the frame remains quarantined.')
        self.pending = True
        self._hold()

    def synchronize(self):
        """Use the actual owned stream; callers cannot certify completion."""
        with self._exclusive():
            if self._capture_in_progress:
                raise RuntimeContractError('Cannot synchronize during capture.')
            try:
                if self._stream is not None:
                    self._stream.synchronize()
            except BaseException as error:
                self._quarantine_cleanup_failure(error, 'completion stream synchronize')
                raise
            self.pending = False
            self._drop_hold_if_complete()

    def retire_graphs(self):
        """Wait for all replays, then actually reset graphs, including failed capture."""
        with self._exclusive():
            if self._capture_in_progress:
                raise RuntimeContractError('Cannot retire a graph during capture.')
            stage = 'retirement stream synchronize'
            try:
                if self._stream is not None:
                    self._stream.synchronize()
                # A failed reset keeps the remaining owner and every strong hold.
                for graph in list(self._graphs):
                    stage = 'retirement graph reset'
                    graph._graph.reset()
                    graph._closed = True
                    graph._graph = None
                    graph._keepalive = ()
                    self._graphs.remove(graph)
            except BaseException as error:
                self._quarantine_cleanup_failure(error, stage)
                raise
            self.pending = self.captured = False
            self._drop_hold_if_complete()

    def require_releasable(self):
        with self._exclusive():
            if self.pending or self._graphs or self._capture_in_progress:
                raise RuntimeContractError(
                    "Counter epoch resources retained until actual completion and graph retirement."
                )

    def release(self):
        with self._exclusive():
            if self.pending or self._graphs:
                raise RuntimeContractError('Counter epoch resources remain pending.')
            with _epoch_registry_lock:
                _epoch_scratch_leases.pop(id(self), None)
                _epoch_pending_holds.pop(id(self), None)
            self.released = True
            self._keepalive = ()
            self.retained.clear()

class _CppCounterEpochGraph:
    """Only this wrapper's replay is supported; no public raw graph escape."""
    def __init__(self, frame, graph, keepalive=()):
        self._frame, self._graph, self._closed = frame, graph, False
        self._keepalive = tuple(keepalive)

    def replay(self, *, stream=None):
        frame = self._frame
        with frame._exclusive():
            frame._healthy()
            if self._closed or self not in frame._graphs:
                raise RuntimeContractError('Owned counter epoch graph is retired.')
            if stream is not None and int(stream.cuda_stream) != frame.stream:
                raise RuntimeContractError('Owned graph replay cannot switch streams.')
            # Torch graph replay uses the current stream, so select the retained
            # owned stream even when the caller's current stream is different.
            import torch
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeContractError('Owned replay cannot be embedded in an unmanaged graph capture.')
            frame.pending = True
            frame._hold()
            try:
                with torch.cuda.stream(frame._stream):
                    self._graph.replay()
            except BaseException as error:
                frame.poisoned = error
                raise

    def close(self):
        if not self._closed:
            import torch
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeContractError('Owned graph close requires execution outside capture.')
            self._frame.retire_graphs()
