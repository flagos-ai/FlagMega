# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Borrow expert slots for shared workspace and restore them asynchronously."""

import os
import time
from contextlib import contextmanager, nullcontext
from threading import Thread

from flagmega.errors import RuntimeContractError
from flagmega.runtime.offload.expert_repacking import _contiguous_slot_ranges


class ExpertWorkspaceBorrow:
    """Borrow expert slots for shared workspace and restore them asynchronously."""

    def borrow_workspace(self, workspace_nbytes: int):
        """Borrow the fixed low-end tail slots for one prefill invocation."""
        ws_slots = (workspace_nbytes + self._slot_bytes - 1) // self._slot_bytes
        if self._kv_slots + ws_slots > len(self._plan):
            raise RuntimeContractError(
                f"Requested {workspace_nbytes} prefill workspace bytes ({ws_slots} slots) beside "
                f"{self._kv_slots} KV slots, exceeding {len(self._plan)} reclaimable slots."
            )
        if (
            self._vmm_arena is not None
            and self._plan[0][0] + workspace_nbytes > self._vmm_arena.lowest_lent_byte_offset()
        ):
            raise RuntimeContractError(
                f"Requested {workspace_nbytes} prefill workspace bytes overlaps VMM-lent KV tail pages."
            )
        self.finish_workspace_restore(keep_evicted_below=ws_slots)
        if ws_slots > 0:
            self._evict_range(0, ws_slots)
            self._ws_slots = max(self._ws_slots, ws_slots)
        return self._resident.narrow(0, self._plan[0][0], workspace_nbytes)

    def _workspace_restore_priority(self, end, route_counts):
        priority = [slot for slot in self._restore_priority if slot < end]
        if route_counts is not None:
            counts = route_counts.to(device="cpu").numpy()
            priority.sort(key=lambda slot: -int(counts[self._plan[slot][1:3]]))
        return priority

    def _copy_workspace_batches(self, end, route_counts, priority):
        import torch

        try:
            # Inference mode is thread-local.
            with (
                torch.inference_mode(),
                torch.cuda.device(self._offsets.device),
                torch.cuda.stream(self._restore_stream),
            ):
                if priority is None:
                    priority = self._workspace_restore_priority(end, route_counts)
                for start in range(0, len(priority), self._restore_chunk_slots):
                    batch = priority[start:start + self._restore_chunk_slots]
                    with self._restore_gate:
                        self._restore_gate.wait_for(
                            lambda: not self._restore_pause_depth or self._restore_stop.is_set(),
                        )
                        if self._restore_stop.is_set():
                            break
                        if self._restore_decode_done is not None:
                            self._restore_stream.wait_event(self._restore_decode_done)
                        try:
                            for low, high in _contiguous_slot_ranges(batch):
                                self._copy_range_async(low, high)
                        finally:
                            self._restore_event.record(self._restore_stream)
                            self._restore_batch_pending = True
                    while not self._restore_stop.is_set():
                        try:
                            if self._restore_event.query():
                                break
                        except RuntimeError as error:
                            if "capturing" not in str(error):
                                raise
                        time.sleep(0.0005)
                    with self._restore_gate:
                        self._restore_batch_pending = False
                        if not self._restore_stop.is_set():
                            self._restore_completed.append(batch)
                        self._restore_gate.notify_all()
        except Exception as error:
            self._restore_error = error
            with self._restore_gate:
                self._restore_batch_pending = False
                self._restore_gate.notify_all()

    def pause_workspace_restore(self):
        """Close the submission gate and drain the one batch already on the copy stream."""
        with self._restore_gate:
            self._restore_pause_depth += 1
            self._restore_gate.wait_for(
                lambda: (
                    not self._restore_batch_pending
                    or self._restore_thread is None
                    or not self._restore_thread.is_alive()
                ),
            )

    def resume_workspace_restore(self):
        """Reopen the gate after ordering the worker behind the submitted device work."""
        with self._restore_gate:
            if not self._restore_pause_depth:
                raise RuntimeContractError("Workspace restore is not paused.")
            self._restore_pause_depth -= 1
            if self._restore_pause_depth == 0:
                if self._restore_thread is not None and self._restore_thread.is_alive():
                    import torch

                    if self._restore_decode_done is None:
                        self._restore_decode_done = torch.cuda.Event()
                    self._restore_decode_done.record(torch.cuda.current_stream(self._offsets.device))
                self._restore_gate.notify_all()

    @contextmanager
    def decode_restore_pause(self):
        """Keep asynchronous workspace copies outside the decode stream's GPU interval."""
        if self._restore_thread is None or not self._restore_thread.is_alive():
            yield
            return
        try:
            self.pause_workspace_restore()
            yield
        finally:
            self.resume_workspace_restore()

    @contextmanager
    def workspace_capture_guard(self):
        """Keep restore submissions and event syncs outside CUDA graph capture."""
        self.pause_workspace_restore()
        try:
            yield
        finally:
            self.resume_workspace_restore()

    def release_workspace_async(self, *, wait_stream=None, route_counts=None, sync_warm_slots: int = 128) -> None:
        """Return workspace experts warmest first, or restore the whole loan synchronously with -1."""
        end = self._ws_slots
        if not end:
            return

        import torch

        warm_limit = int(os.environ.get("FLAGMEGA_WORKSPACE_SYNC_WARM_SLOTS", sync_warm_slots))
        sync_warm_slots = end if warm_limit == -1 else min(end, max(0, warm_limit))
        self._ws_slots = 0
        self._restore_end = self._restore_cursor = end
        self._restore_pending_slots = set(range(end))
        if self._offsets.device.type != "cuda":
            self.finish_workspace_restore()
            return
        if self._restore_stream is None:
            self._restore_stream = torch.cuda.Stream(device=self._offsets.device)
            self._restore_event = torch.cuda.Event()
        if wait_stream is None:
            wait_stream = torch.cuda.current_stream(self._offsets.device)
        self._restore_stream.wait_stream(wait_stream)
        priority = None
        if sync_warm_slots > 0:
            with torch.cuda.stream(self._restore_stream):
                priority = (range(end) if sync_warm_slots == end
                            else self._workspace_restore_priority(end, route_counts))
                warm = priority[:sync_warm_slots]
                for low, high in _contiguous_slot_ranges(warm):
                    self._copy_range_async(low, high)
            self._restore_stream.synchronize()
            with torch.cuda.stream(wait_stream):
                for low, high in _contiguous_slot_ranges(warm):
                    self._reattach_range(low, high)
            self._restore_pending_slots.difference_update(warm)
            self._restore_cursor = max(self._restore_pending_slots, default=-1) + 1
            priority = priority[len(warm):]
            if not priority:
                return
        self._restore_stop.clear()
        self._restore_thread = Thread(
            target=self._copy_workspace_batches, args=(end, route_counts, priority), daemon=True,
        )
        self._restore_thread.start()

    def _stop_workspace_worker(self):
        thread = self._restore_thread
        if thread is not None:
            with self._restore_gate:
                self._restore_stop.set()
                self._restore_gate.notify_all()
            thread.join()
            self._restore_thread = None
        self._restore_decode_done = None
        self._restore_batch_pending = False
        if self._restore_error is not None:
            error, self._restore_error = self._restore_error, None
            self._restore_stream.synchronize()
            raise RuntimeContractError("The workspace restore copy failed.") from error

    def _take_completed_workspace_slots(self):
        completed = []
        while self._restore_completed:
            completed.extend(self._restore_completed.popleft())
        self._restore_pending_slots.difference_update(completed)
        return completed

    def poll_workspace_restore(self, *, stream=None) -> bool:
        """Publish contiguous ranges whose copies have finished on the restore stream."""
        if self._restore_error is not None:
            self._stop_workspace_worker()
        completed = self._take_completed_workspace_slots()
        if not completed:
            return False

        import torch

        with nullcontext() if stream is None else torch.cuda.stream(stream):
            for start, end in _contiguous_slot_ranges(completed):
                self._reattach_range(start, end)
        self._restore_cursor = max(self._restore_pending_slots, default=-1) + 1
        return True

    @property
    def workspace_restore_pending(self) -> bool:
        return self._restore_cursor != 0

    def finish_workspace_restore(self, *, stream=None, keep_evicted_below: int = 0,
                                 restore_clock: bool = False) -> None:
        """Stop the worker and restore only slots outside a potential new loan."""
        end = self._restore_end
        if end:
            self._stop_workspace_worker()
        self._take_completed_workspace_slots()
        if self._clock_table is not None:
            # A promoted expert may still own a core slot after all copies finish.
            self._workspace_clock_end = max(self._workspace_clock_end, end)
        clock_end = min(self._workspace_clock_end, len(self._plan) - self._kv_slots) if restore_clock else 0
        if max(self._restore_cursor, clock_end) > keep_evicted_below:
            import torch

            with nullcontext() if stream is None else torch.cuda.stream(stream):
                for start, end in _contiguous_slot_ranges(
                    slot for slot in self._restore_pending_slots if slot >= keep_evicted_below
                ):
                    self._copy_range_async(start, end)
                if clock_end > keep_evicted_below:
                    self._restore_clock_slots(keep_evicted_below, clock_end)
                    self._workspace_clock_end = keep_evicted_below
                else:
                    self._reattach_range(keep_evicted_below, self._restore_cursor)
                if stream is None and self._offsets.device.type == "cuda":
                    torch.cuda.synchronize(self._offsets.device)
        self._restore_end = self._restore_cursor = 0
        self._restore_pending_slots.clear()
