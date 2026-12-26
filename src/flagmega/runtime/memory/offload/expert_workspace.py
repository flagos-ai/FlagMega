# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Borrow expert slots for shared workspace and restore them asynchronously."""

from threading import Thread

from flagmega.errors import RuntimeContractError
from flagmega.runtime.memory.offload.expert_repacking import _contiguous_slot_ranges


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

    def _copy_workspace_batches(self, end, route_counts=None):
        import torch

        try:
            # Inference mode is thread-local, including when the arena
            # was created inside an inference-mode request on another thread.
            with (
                torch.inference_mode(),
                torch.cuda.device(self._offsets.device),
                torch.cuda.stream(self._restore_stream),
            ):
                priority = [slot for slot in self._restore_priority if slot < end]
                if route_counts is not None:
                    counts = route_counts.to(device="cpu").numpy()
                    priority.sort(key=lambda slot: -int(counts[self._plan[slot][1:3]]))
                for start in range(0, end, self._restore_chunk_slots):
                    if self._restore_stop.is_set():
                        break
                    batch = priority[start:start + self._restore_chunk_slots]
                    with self._restore_batch_lock:
                        for low, high in _contiguous_slot_ranges(batch):
                            self._copy_range_async(low, high)
                        self._restore_event.record(self._restore_stream)
                    self._restore_event.synchronize()
                    self._restore_completed.append(batch)
        except Exception as error:
            self._restore_error = error

    def workspace_capture_guard(self):
        """Keep restore submissions outside CUDA graph capture."""
        return self._restore_batch_lock

    def release_workspace_async(self, *, wait_stream=None, route_counts=None) -> None:
        """Start returning workspace experts on a copy stream, warmest first."""
        end = self._ws_slots
        if not end:
            return

        import torch

        self._ws_slots = 0
        self._restore_end = self._restore_cursor = end
        self._restore_pending_slots = set(range(end))
        if self._offsets.device.type != "cuda":
            self.finish_workspace_restore()
            return
        if self._restore_stream is None:
            self._restore_stream = torch.cuda.Stream(device=self._offsets.device)
            self._restore_event = torch.cuda.Event()
        if wait_stream is not None:
            self._restore_stream.wait_stream(wait_stream)
        self._restore_stop.clear()
        self._restore_thread = Thread(target=self._copy_workspace_batches, args=(end, route_counts), daemon=True)
        self._restore_thread.start()

    def _stop_workspace_worker(self):
        thread = self._restore_thread
        if thread is not None:
            self._restore_stop.set()
            thread.join()
            self._restore_thread = None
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

        from contextlib import nullcontext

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
            from contextlib import nullcontext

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
