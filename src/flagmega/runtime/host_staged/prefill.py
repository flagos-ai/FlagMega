# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dispatch chunked host-staged prefill and auxiliary outputs."""

import os
from contextlib import ExitStack

from flagmega.errors import RuntimeContractError
from flagmega.runtime.core.tensor_abi import _torch

VERIFY_PREFILL_MAX_TOKENS = 64


class HostBucketPrefill:
    """Dispatch chunked host-staged prefill and auxiliary outputs."""

    def _prefill_chunks(self, tokens):
        chunks = list(tokens.split(self.max_prefill_tokens))
        # A backend sharing repacked weights may only implement full prefill
        # chunks. Replay a partial tail through its compatible decode bucket.
        required = getattr(self._decode, "required_prefill_chunk_size", None)
        if required is not None:
            if required != self.max_prefill_tokens:
                raise RuntimeContractError("Native prefill chunk size differs from the artifact limit.")
            if chunks[-1].numel() != required:
                chunks[-1:] = chunks[-1].split(1)
        return chunks

    def _prefill_chunk_size(self, count, tail_borrow, *, direct_taps):
        cap = self._capped_prefill_chunk_tokens(count)
        if tail_borrow is None or cap <= self._small_t_max:
            return cap
        available = tail_borrow.available_workspace_bytes
        while cap > self._small_t_max:
            bucket = self.select_bucket({"tokens": cap})
            if bucket not in self._prefill_borrow_plans:
                return cap
            plan = self._dynamic_prefill_borrow_plan(bucket, cap, external_taps=direct_taps and cap == count)
            if plan["total_bytes"] <= available:
                return cap
            cap //= 2
        raise RuntimeContractError(f"Available prefill workspace ({available} B) cannot fit a prefill chunk.")

    def _direct_prefill_taps(self, count, taps, *, chunk=None):
        if (taps is None or not self._small_t_max < count <= self.max_prefill_tokens
                or chunk is not None and chunk != count):
            return None
        bucket = self.select_bucket({"tokens": count})
        return taps if taps.shape[0] == self._prefill_tap_rows(count, bucket) else None

    def _require_prefill_tap_coverage(self, chunks, tail_rows):
        for chunk in reversed(chunks):
            size = chunk.numel()
            rows = min(size, tail_rows)
            bucket = self.select_bucket({"tokens": size})
            if rows > self._prefill_tap_rows(size, bucket):
                raise RuntimeContractError("The selected prefill buckets cannot supply the requested tap suffix.")
            tail_rows -= rows
            if not tail_rows:
                break

    def _borrow_prefill_slabs(self, tail_borrow, chunks, peak_chunk, direct_taps, resources, *, prompt_tokens=0):
        if tail_borrow is None or peak_chunk < 2:
            return None, None
        bucket_sizes = {}
        for chunk in chunks:
            size = chunk.numel()
            if size > self._small_t_max:
                bucket = self.select_bucket({"tokens": size})
                if bucket in self._prefill_borrow_plans:
                    bucket_sizes[bucket] = max(bucket_sizes.get(bucket, 0), size)
        plans = {
            bucket: self._dynamic_prefill_borrow_plan(bucket, size, external_taps=direct_taps is not None)
            for bucket, size in bucket_sizes.items()
        }
        staging_offset = max((plan["staging_offset"] for plan in plans.values()), default=0)
        peak_bucket = self.select_bucket({"tokens": peak_chunk})
        peak_plan = plans.get(peak_bucket)
        if peak_plan is None:
            staging_nbytes = self._prefill_staging_nbytes(peak_chunk)
            aux_nbytes = self._prefill_auxiliary_nbytes(
                peak_chunk, bucket=peak_bucket, external_taps=direct_taps is not None,
            )
        else:
            staging_nbytes = peak_plan["staging_nbytes"]
            aux_nbytes = peak_plan["auxiliary_nbytes"]
        borrowed = tail_borrow.borrow_workspace(staging_offset + staging_nbytes + aux_nbytes)
        resources.callback(self._release_prefill_workspace, tail_borrow, prompt_tokens)
        for bucket_id, plan in plans.items():
            runtime = self.bucket_runtime(bucket_id)
            # Prepared programs retain the bucket-sized workspace bound at load.
            # Every loan starts at the same address and the active shape sizes its accesses.
            if plan["cold_nbytes"]:
                runtime._active_cold_staging = (
                    borrowed.narrow(0, plan["cold_offset"], plan["cold_nbytes"]),
                    plan["cold_banks"], plan["cold_slots"],
                )
        return (
            borrowed.narrow(0, staging_offset, staging_nbytes),
            borrowed.narrow(0, staging_offset + staging_nbytes, aux_nbytes),
        )

    def prefill_into(self, logits, next_token, prompt_tokens, state, *, dflash_taps_out=None, require_logits=True):
        """Prefill state and predict the next token, optionally omitting logits when taps are requested."""
        torch = _torch()
        with self._host_submission(), ExitStack() as resources:
            tokens = torch.as_tensor(prompt_tokens, device="cpu")
            if (tokens.ndim != 1 or not tokens.numel()
                    or tokens.dtype not in (torch.int32, torch.int64)
                    or tokens.min().item() < 0 or tokens.max().item() >= self._decode._config["vocab_size"]):
                raise RuntimeContractError("Host prefill requires a nonempty vector of valid token IDs.")
            if state.length + tokens.numel() > self._decode._capacity:
                raise RuntimeContractError("Host prefill exceeds artifact cache capacity.")
            self._require_committed(state)
            self._flush_verify_gdn(state)
            tail_rows = 0
            if dflash_taps_out is not None:
                tail_rows = dflash_taps_out.shape[0] if dflash_taps_out.ndim else 0
                if not 1 <= tail_rows <= tokens.numel():
                    raise RuntimeContractError("Prefill tap rows must be between one and the prompt length.")
                self._validate_taps(dflash_taps_out, tail_rows)
            limit = int(os.environ.get("FLAGMEGA_VERIFY_PREFILL_MAX_TOKENS", VERIFY_PREFILL_MAX_TOKENS))
            count = tokens.numel()
            unified = self._unified_small_t
            if self.has_dflash2_verify and self._verify_head is not None and (
                    unified and count <= max(self._small_t_max, limit)
                    or not unified and dflash_taps_out is not None and not require_logits
                    and 2 <= count <= limit and state.length + ((count + 7) // 8) * 8 <= self._decode._capacity):
                self._prefill_via_verify(logits, next_token, tokens, state, dflash_taps_out=dflash_taps_out,
                                         require_logits=require_logits)
                return
            self._decode.ensure_kv_capacity(state, state.length + count)
            tail_borrow = getattr(self._decode, "_tail_borrow", None) if self._borrowed_prefill_workspace else None
            direct_taps = self._direct_prefill_taps(count, dflash_taps_out)
            if getattr(self._decode, "required_prefill_chunk_size", None) is not None:
                chunks = self._prefill_chunks(tokens.to(dtype=torch.int64))
                peak_chunk = max(chunk.numel() for chunk in chunks)
            else:
                peak_chunk = self._prefill_chunk_size(count, tail_borrow, direct_taps=direct_taps is not None)
                chunks = list(tokens.to(dtype=torch.int64).split(peak_chunk))
            direct_taps = self._direct_prefill_taps(count, direct_taps, chunk=peak_chunk)
            if dflash_taps_out is not None and direct_taps is None:
                self._require_prefill_tap_coverage(chunks, tail_rows)
            staging_slab, auxiliary_slab = self._borrow_prefill_slabs(
                tail_borrow, chunks, peak_chunk, direct_taps, resources, prompt_tokens=count,
            )
            context_size = len(state.context)
            contexts = []
            cur_ctx = list(state.context)
            for chunk in chunks:
                contexts.append(list(cur_ctx))
                cur_ctx = (cur_ctx + chunk.tolist())[-context_size:] if context_size else []
            if peak_chunk >= 2:
                self._decode._ensure_prefill_staging(state, peak_chunk, slots=2, device_slab=staging_slab)
            from concurrent.futures import ThreadPoolExecutor

            use_prefetch = len(chunks) > 1
            pool = resources.enter_context(ThreadPoolExecutor(max_workers=1)) if use_prefetch else None
            future = None
            remaining = tokens.numel()
            for idx, (chunk, chunk_ctx) in enumerate(zip(chunks, contexts, strict=True)):
                slot = idx & 1
                if future is not None:
                    views, extent, slot = future.result()
                    future = None
                else:
                    views, extent, slot = self._decode._prefill_rows_host(
                        chunk, chunk_ctx, state, peak_chunk, slot=slot,
                    )
                ids, rows = self._decode._prefill_rows_commit(views, extent, state, slot=slot)
                if use_prefetch and idx + 1 < len(chunks) and chunks[idx + 1].numel() > 1:
                    future = pool.submit(
                        self._decode._prefill_rows_host,
                        chunks[idx + 1], contexts[idx + 1], state, peak_chunk, (idx + 1) & 1,
                    )
                size = chunk.numel()
                tail_end = tail_rows - remaining + size
                remaining -= size
                auxiliaries = self._prefill_chunk(
                    logits, next_token, chunk, ids, rows, state, context_size,
                    auxiliary_slab=auxiliary_slab, direct_taps=direct_taps, require_logits=require_logits,
                    warmup_prompt_tokens=tokens.numel() if remaining == 0 else 0,
                )
                if dflash_taps_out is not None and direct_taps is None and tail_end > 0:
                    count = min(size, tail_end)
                    dflash_taps_out[tail_end - count:tail_end].copy_(auxiliaries[0][-count:])

    def _release_prefill_workspace(self, tail_borrow, prompt_tokens=0):
        runtime = self._runtimes.get(self.last_bucket_id)
        stager = getattr(runtime, "_cold_stager", None)
        tail_borrow.release_workspace_async(
            wait_stream=self._cuda_stream, route_counts=getattr(stager, "final_route_counts", None),
            sync_warm_slots=-1 if prompt_tokens >= 2048 else 0,
        )

    def _restore_verify_workspace(self):
        tail_borrow = getattr(self._decode, "_tail_borrow", None)
        if tail_borrow is None or not tail_borrow.workspace_restore_pending:
            return
        tail_borrow.poll_workspace_restore(stream=self._cuda_stream)

    def _prefill_via_verify(self, logits, next_token, tokens, state, *, dflash_taps_out=None,
                            require_logits=False, capture_graph=True):
        torch = _torch()
        total = tokens.numel()
        unified = self._unified_small_t
        if self._verify_head is None or (unified and require_logits and self._verify_logits is None):
            raise RuntimeContractError("Transactional prefill requires a bound verification head.")
        width = self._verify_max
        capacity = total if unified else -(-total // width) * width
        self._decode.ensure_kv_capacity(state, state.length + capacity)
        runtime = self.bucket_runtime(self._verify_bucket_id)
        context_size = len(state.context)
        tap_start = total - dflash_taps_out.shape[0] if dflash_taps_out is not None else total
        tokens = tokens.to(dtype=torch.int64)
        last_taps = None
        for offset in range(0, total, width):
            end = min(offset + width, total)
            n_keep = end - offset
            chunk = tokens[offset:end]
            chunk_ids = chunk if unified or n_keep == width else torch.cat(
                (chunk, tokens[-1:].expand(width - n_keep)),
            )
            active = chunk_ids.numel()
            transaction = self._verify_transaction(runtime, logits, state, active)
            taps, head_input = transaction.outputs
            ids, rows = self._decode._prefill_rows(
                chunk_ids, state.context, transaction, active, host_slot=transaction.next_staging_slot(),
            )
            with self._decode_restore_pause():
                self._restore_verify_workspace()
                if capture_graph:
                    self._submit_verify(runtime, state, transaction, ids, rows, taps)
                else:
                    self._submit_verify(runtime, state, transaction, ids, rows, taps, capture_graph=False)
            last_taps = taps[:n_keep]
            start = max(offset, tap_start)
            if start < end:
                dflash_taps_out[start - tap_start:end - tap_start].copy_(taps[start - offset:n_keep])
            if end == total:
                if unified:
                    hidden = head_input[n_keep - 1:n_keep]
                    best = transaction.single_token
                    transaction.replay("greedy", (hidden, best),
                                       lambda hidden=hidden, best=best: self._verify_head(hidden, None, best))
                    next_token.copy_(best)
                    if require_logits:
                        self._verify_logits(hidden, logits)
                else:
                    transaction.seeds[:-1, 0].copy_(ids[1:])
                    transaction.seeds[-1:, 0].copy_(ids[-1:])
                    self._verify_head(head_input, transaction.seeds, transaction.next_tokens_8)
                    next_token.copy_(transaction.next_tokens_8[n_keep - 1])
            lazy_gdn = getattr(self, "_lazy_gdn_commit", False)
            if lazy_gdn:
                if state.verify_buffers is not None:
                    state.verify_buffers.pending_gdn_keep = 0
                state.verify_buffers = transaction
                self._commit_verify_prefix(state, n_keep, lazy_gdn=lazy_gdn)
                transaction.pending_gdn_keep = n_keep
            else:
                self._commit_verify_prefix(state, n_keep)
            state.context[:] = (state.context + chunk.tolist())[-context_size:] if context_size else []
            state.length += n_keep
            state.staged_token = state.staged_token_value = None
        return (last_taps,)

    def _prefill_chunk(self, logits, next_token, chunk, ids, rows, state, context_size, *,
                       auxiliary_slab=None, direct_taps=None, require_logits=True, warmup_prompt_tokens=0):
        size = chunk.numel()
        if self._unified_small_t and size <= self._small_t_max:
            return self._prefill_via_verify(logits, next_token, chunk, state, require_logits=require_logits)
        if size == 1:
            self.run_into(logits, next_token, ids, state)
            return getattr(state, "dflash_outputs", ())
        self._flush_verify_gdn(state)
        bucket_id = self.select_bucket({"tokens": size})
        runtime = self.bucket_runtime(bucket_id)
        auxiliary = self._prefill_auxiliaries(size, bucket=bucket_id, storage=auxiliary_slab, direct_taps=direct_taps)
        arguments = self._decode._prefill_arguments(
            runtime, ids, rows, logits, next_token, state, dflash_outputs=auxiliary,
        ) if auxiliary else self._decode._prefill_arguments(runtime, ids, rows, logits, next_token, state)
        runtime._prefill_clock_tokens = warmup_prompt_tokens
        try:
            self._submit(bucket_id, arguments, cuda_graph=False)
        finally:
            runtime._prefill_clock_tokens = 0
        if size % 2:
            state.history, state.next_history = state.next_history, state.history
            state.history_swapped = not state.history_swapped
        else:
            for history, updated in zip(state.history, state.next_history, strict=True):
                history.copy_(updated, non_blocking=True)
        state.context[:] = (state.context + chunk.tolist())[-context_size:] if context_size else []
        state.length += size
        state.staged_token = state.staged_token_value = None
        return auxiliary

    def _prefill_auxiliaries(self, size, *, bucket=None, storage=None, direct_taps=None):
        torch = _torch()
        outputs = [] if direct_taps is None else [direct_taps]
        offset = 0
        for shape, dtype in self._prefill_auxiliary_specs(
            size, bucket=bucket, external_taps=direct_taps is not None,
        ):
            if storage is None:
                outputs.append(torch.empty(shape, dtype=dtype, device=self.device))
            else:
                nbytes = shape[0] * shape[1] * dtype.itemsize
                outputs.append(storage.narrow(0, offset, nbytes).view(dtype).view(shape))
                offset += nbytes
        return tuple(outputs)
