# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dispatch compact runtime tensors over one readonly image and scratch arena."""


from flagmega.errors import RuntimeContractError
from flagmega.ir.schemas.states.speculative_verify import (
    LEGACY_VERIFY_TOKENS,
    verify_uses_external_head,
)
from flagmega.runtime.entries.tensor_abi import _torch
from flagmega.runtime.programs.verify_transaction import VerifyTransaction

VERIFY_PREFILL_MAX_TOKENS = 64


class HostVerifySubmission:
    def _require_committed(self, state):
        transaction = getattr(state, "verify_buffers", None)
        if transaction is None:
            return
        if transaction.pending is not None:
            raise RuntimeContractError("Commit or reset the current verification before advancing the sequence.")
        transaction.wait_for_commit(self._cuda_stream)

    @staticmethod
    def _flush_verify_gdn(state):
        transaction = getattr(state, "verify_buffers", None)
        if transaction is not None and transaction.pending_gdn_keep:
            from flagmega.runtime.backends.triton.verify_state_runtime import flush_pending_gdn

            flush_pending_gdn(state.gdn.recurrent, state.verify_trace, transaction.pending_gdn_keep)
            transaction.pending_gdn_keep = 0

    def _verify_transaction(self, runtime, logits, state, active_tokens=LEGACY_VERIFY_TOKENS):
        transactions = getattr(state, "verify_transactions", None)
        if transactions is None:
            transactions = state.verify_transactions = {}
        if active_tokens not in transactions:
            packed_bytes = sum(
                active_tokens * table.packed_token_bytes for table, descriptor in self._decode._staged_rows
                if self._decode._prefill_packed_q8(descriptor, active_tokens)
            )
            transactions[active_tokens] = VerifyTransaction(
                self._prefill_auxiliaries(active_tokens), logits, packed_bytes,
                external_head=verify_uses_external_head(runtime.ir_module.metadata), tokens=active_tokens,
                graph_pool=getattr(self, "_graph_pool", None),
            )
        transaction = transactions[active_tokens]
        if active_tokens == LEGACY_VERIFY_TOKENS and state.verify_buffers is None:
            state.verify_buffers = transaction
        return transaction

    def _verify_input_ids(self, draft_ids):
        torch = _torch()
        if type(draft_ids) is list and all(type(token) is int for token in draft_ids):
            input_tokens = tuple(draft_ids)
        else:
            ids = torch.as_tensor(draft_ids, device="cpu")
            if ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
                raise RuntimeContractError("Verification requires a vector of integer input IDs.")
            input_tokens = tuple(ids.tolist())
        widths = range(1, LEGACY_VERIFY_TOKENS + 1) if self._unified_small_t else (LEGACY_VERIFY_TOKENS,)
        if len(input_tokens) not in widths:
            raise RuntimeContractError("Verification input width is outside the supported window.")
        if min(input_tokens) < 0 or max(input_tokens) >= self._decode._config["vocab_size"]:
            raise RuntimeContractError("Verification requires valid vocabulary IDs.")
        return input_tokens

    def verify_into(self, logits, next_tokens_8, dflash_taps_8, draft_ids_8, state, *,
                    preseed_ids=None, on_taps=None, host_result=None):
        """Verify a window of input IDs, including its anchor, into caller-owned outputs."""
        torch = _torch()
        with self._host_submission():
            self._require_committed(state)
            input_tokens = self._verify_input_ids(draft_ids_8)
            width = len(input_tokens)
            self._validate_taps(dflash_taps_8, width)
            if (self._verify_head is None or next_tokens_8.shape != (width,) or next_tokens_8.dtype != torch.int32
                    or str(next_tokens_8.device) != self.device or not next_tokens_8.is_contiguous()):
                raise RuntimeContractError("Verification requires a bound SM120 head and an INT32 token output.")
            if host_result is not None:
                host_tokens, _ = host_result
                if (host_tokens.shape != (width,) or host_tokens.dtype != torch.int32
                        or host_tokens.device.type != "cpu" or not host_tokens.is_pinned()
                        or not host_tokens.is_contiguous()):
                    raise RuntimeContractError("Verification host output requires contiguous pinned INT32 tokens.")
            if preseed_ids is not None:
                if not isinstance(preseed_ids, torch.Tensor):
                    preseed_ids = torch.as_tensor(preseed_ids, device="cpu")
                if preseed_ids.ndim == 1:
                    preseed_ids = preseed_ids[:, None]
                if preseed_ids.ndim != 2 or preseed_ids.shape[0] != width or preseed_ids.shape[1] > 256:
                    raise RuntimeContractError(f"Expected {width} rows of up to 256 verification seeds.")
            self._decode.ensure_kv_capacity(state, state.length + width)
            self._restore_verify_workspace()
            runtime = self.bucket_runtime(self._verify_bucket_id)
            transaction = self._verify_transaction(runtime, logits, state, width)
            transaction.input_ids_array[:] = input_tokens
            slot = transaction.next_staging_slot()
            submitted = preseed_ids is None and host_result is not None and self._submit_cached_verify(
                runtime, state, transaction, dflash_taps_8, next_tokens_8, host_result, slot,
            )
            if not submitted:
                staged, rows = self._decode._prefill_rows(
                    transaction.input_ids, state.context, transaction, width, host_slot=slot,
                )
                self._submit_verify(runtime, state, transaction, staged, rows, dflash_taps_8)
                transaction.taps_ready.record()
            if state.verify_buffers is not None:
                state.verify_buffers.pending_gdn_keep = 0
            self.ev_taps_ready = transaction.taps_ready
            state.verify_buffers = transaction
            transaction.pending = state.length, input_tokens
            if transaction.logits is not None:
                logits.copy_(transaction.logits)
            if not submitted:
                self._run_verify_head(transaction, staged, transaction.outputs[1], next_tokens_8, preseed_ids,
                                      host_output=None if host_result is None else host_tokens)
                if host_result is not None:
                    host_result[1].record()
            if on_taps is not None:
                on_taps(transaction.taps_ready, dflash_taps_8)
            return next_tokens_8, dflash_taps_8

    def _verify_graph_references(self, state, transaction, staging):
        return (
            staging, transaction.logits, transaction.last_token, transaction.outputs[1],
            *self._decode._reference_tensors(state), *state.history, state.verify_trace,
        )

    def _submit_cached_verify(self, runtime, state, transaction, taps, output, host_result, slot):
        cached = transaction.prebound_graph
        staging = transaction.packed_verify_rows
        gather = getattr(self._decode, "_native_verify_gather", None)
        stream = self._cuda_stream
        if (cached is None or staging is None or transaction.logits is not None or gather is None
                or stream is None or self._last_stream is not stream or getattr(runtime, "_small_t_cpu", None)):
            return False
        references = self._verify_graph_references(state, transaction, staging)
        if (taps.data_ptr() != cached[1] or len(references) != len(cached[0])
                or any(a is not b for a, b in zip(references, cached[0], strict=True))):
            return False
        host, ready = staging.hosts[slot]
        host_tokens, visible = host_result
        active = stream.cuda_stream
        head = transaction.cached_graph("head", (transaction.outputs[1], staging.ids, transaction.seeds,
                                                  output, host_tokens), active, mode=True)
        unpack = transaction.cached_graph("packed_q8", staging.decode_bindings, active)
        if (head is None or unpack is None or not ready.cuda_event or not ready.query()
                or not visible.cuda_event or not transaction.taps_ready.cuda_event):
            return False
        with runtime._prebound_native_verify_graph(cached[2]) as graph:
            if graph is None or not gather.copy_and_launch(
                transaction.input_ids, state.context, host, staging, ready.cuda_event, active, unpack,
                sequence=(graph.handle, transaction.taps_ready.cuda_event, head.handle, visible.cuda_event),
            ):
                return False
            runtime.graph_replay_count += 1
        self.last_bucket_id = self._verify_bucket_id
        return True

    def _submit_verify(self, runtime, state, transaction, ids, rows, taps, *, capture_graph=True):
        _, head_input = transaction.outputs
        cached = transaction.prebound_graph
        staging = transaction.packed_verify_rows
        if staging is None and getattr(runtime, "_prebound_bank_graph", None) is not None:
            staging = transaction.unpacked_verify_rows
        if staging is not None:
            references = self._verify_graph_references(state, transaction, staging)
            taps_address = taps.data_ptr()
            if (capture_graph and cached is not None and taps_address == cached[1]
                    and self._last_stream is self._cuda_stream
                    and len(references) == len(cached[0])
                    and all(a is b for a, b in zip(references, cached[0], strict=True))
                    and runtime._replay_prebound_bank_graph(cached[2])):
                self.last_bucket_id = self._verify_bucket_id
                return
        arguments = self._decode._prefill_arguments(
            runtime, ids, rows, transaction.logits, transaction.last_token, state,
            dflash_outputs=(taps, head_input),
        )
        if capture_graph:
            self._submit(self._verify_bucket_id, arguments)
        else:
            self._submit(self._verify_bucket_id, arguments, cuda_graph=False)
        if staging is not None:
            binding = runtime._prebound_bank_graph(arguments, self._cuda_stream)
            transaction.prebound_graph = None if binding is None else (references, taps_address, binding)

    def _run_verify_head(self, transaction, ids, hidden, output, preseed_ids, *, host_output=None):
        default_seeds = preseed_ids is None
        seeds = transaction.seeds if default_seeds else transaction.seed_buffer(preseed_ids.shape[1])
        if not default_seeds:
            seeds.copy_(preseed_ids)

        bindings = (hidden, ids, seeds, output)
        if host_output is not None:
            bindings += (host_output,)
        if seeds.device.type == "cuda":
            stream = _torch()._C._cuda_getCurrentRawStream(seeds.get_device())
            graph = transaction.cached_graph("head", bindings, stream, mode=default_seeds)
            if graph is not None:
                graph.launch(stream)
                return

        def launch():
            if default_seeds:
                seeds[:-1, 0].copy_(ids[1:])
                seeds[-1:, 0].copy_(ids[-1:])
            self._verify_head(hidden, seeds, output)
            if host_output is not None:
                host_output.copy_(output, non_blocking=True)

        transaction.replay("head", bindings, launch, mode=default_seeds, stable_bindings=True)

    @staticmethod
    def _commit_verify_prefix(state, n_keep, *, lazy_gdn=False):
        from flagmega.runtime.backends.triton.verify_state_runtime import verify_commit_fused_960cta

        verify_commit_fused_960cta(
            state.gdn.recurrent, state.gdn.convolution, state.history[0],
            state.paged.seq_lens, state.index.kv_caches, state.index.seq_lens,
            state.index.block_table, None, state.verify_trace, n_keep=n_keep, pooled_ready=True,
            **({"lazy_gdn": True} if lazy_gdn else {}),
        )

    def commit_verify(self, n_keep, accepted_tokens, state, *, stream=None):
        """Advance the live state through the verified input prefix."""
        accepted = tuple(accepted_tokens)
        torch = _torch()
        with self._lock:
            transaction = state.verify_buffers
            if transaction is None or transaction.pending is None:
                raise RuntimeContractError("There is no pending verification to commit.")
            position, inputs = transaction.pending
            if (type(n_keep) is not int or not 1 <= n_keep <= len(inputs) or state.length != position
                    or len(accepted) != n_keep or accepted[:-1] != inputs[1:n_keep]):
                raise RuntimeContractError("Commit does not match the pending verification prefix.")
            active = transaction.commit_stream if stream is None else stream
            if str(active.device) != self.device:
                raise RuntimeContractError("Verification commit stream belongs to another device.")
            lazy_gdn = getattr(self, "_lazy_gdn_commit", False)
            active.wait_event(transaction.taps_ready)
            with torch.cuda.stream(active):
                self._commit_verify_prefix(state, n_keep, **({"lazy_gdn": True} if lazy_gdn else {}))
                transaction.committed.record()
            transaction.pending_gdn_keep = n_keep if lazy_gdn else 0
            width = len(state.context)
            state.context[:] = (state.context + list(inputs[:n_keep]))[-width:] if width else []
            state.length += n_keep
            state.staged_token = state.staged_token_value = None
            transaction.commit_in_flight = True
            transaction.pending = None
            tail_borrow = getattr(getattr(self, "_decode", None), "_tail_borrow", None)
            if tail_borrow is not None and tail_borrow.workspace_restore_pending:
                tail_borrow.poll_workspace_restore(stream=self._cuda_stream)
