# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run speculative verification and commit accepted prefixes."""

import os
from contextlib import nullcontext
from functools import cached_property

from flagmega.errors import RuntimeContractError
from flagmega.ir.schemas.states.speculative_verify import (
    LEGACY_VERIFY_TOKENS,
    verify_uses_external_head,
)
from flagmega.runtime.core.tensor_abi import _torch
from flagmega.runtime.host_staged.verify_transaction import VerifyTransaction


class HostBucketVerify:
    """Run speculative verification and commit accepted prefixes."""

    @cached_property
    def supports_tree_verify(self):
        """Detect tree readers in the packaged verify bucket."""
        if (not getattr(self, "_lazy_gdn_commit", False)
                or not getattr(self, "_unified_small_t", False)):
            return False
        runtime = self.bucket_runtime(self._verify_bucket_id)
        if runtime.ir_module.metadata.get("sm120_tree_verify") is True:
            return True
        stages = set()
        for record in (getattr(runtime, "codegen", None) or {}).get("program_sources", ()):
            if "source" not in record:
                continue
            source = (runtime.artifact / record["source"]).read_text()
            if "_tree_meta_ptr" in source and "_verify_conv(" in source:
                stages.add("recurrent")
            if "TREE_VERIFY_ENABLED=True" in source and "gqa_decode_fp8" in source:
                stages.add("attention")
            if "rotary_tree = " in source and "_flagmega_rotary_tree_depth(" in source:
                stages.add("rotary")
        return stages == {"recurrent", "attention", "rotary"}

    def _verify_source_has(self, marker):
        runtime = self.bucket_runtime(self._verify_bucket_id)
        sources = (getattr(runtime, "codegen", None) or {}).get("program_sources", ())
        return any(marker in (runtime.artifact / record["source"]).read_text()
                   for record in sources if "source" in record)

    @cached_property
    def supports_lazy_tree_gdn(self):
        """Whether the packaged recurrent scan consumes the pending path."""
        return self.supports_tree_verify and self._verify_source_has("_pending_tree_path")

    @cached_property
    def supports_fp32_tree_attention(self):
        """Whether the packaged tree attention supports a 64-column guard."""
        return self.supports_tree_verify and self._verify_source_has("_fp8_tree_fp32_exact")

    def _set_verify_tree(self, state, width, parents, depths):
        if not parents:
            if depths:
                raise RuntimeContractError("Linear verification requires zero packed tree depths.")
            if getattr(getattr(state, "verify_trace", None), "_active_tree", None) is not None:
                self._clear_verify_tree(state)
            return None
        if (os.environ.get("FLAGMEGA_DSPARK_TREE_VERIFY") != "1" or not self.supports_tree_verify
                or state.index is not None or state.history or state.paged.config.kv_quant != "fp8_e4m3"):
            raise RuntimeContractError("The verify bucket does not support FP8 speculative trees.")
        if (not 2 <= width <= 16 or not 0 < parents < 1 << (width * 4)
                or not 0 < depths < 1 << (width * 4) or (parents | depths) & 15):
            raise RuntimeContractError("Expected packed tree parents and depths for the verify width.")
        trace = state.verify_trace
        words = (width, parents, depths)
        if getattr(trace, "_active_tree", None) == words:
            return trace._active_tree_parents
        unpacked_parents = tuple((parents >> (4 * slot)) & 15 for slot in range(width))
        unpacked_depths = tuple((depths >> (4 * slot)) & 15 for slot in range(width))
        if any(parent >= slot or unpacked_depths[slot] != 1 + unpacked_depths[parent]
               for slot, parent in enumerate(unpacked_parents[1:], 1)):
            raise RuntimeContractError("Tree parents and depths must describe a topologically ordered tree.")
        torch = _torch()
        ring = getattr(trace, "_tree_meta_ring", None)
        if ring is None:
            ring = torch.empty((16, 5), dtype=torch.int32).pin_memory()
            trace._tree_meta_ring = ring
            trace._tree_meta_cursor = 0
        slot = trace._tree_meta_cursor & 15
        trace._tree_meta_cursor = slot + 1
        host = ring[slot]
        values = (0x54524545, parents & 0xffffffff, parents >> 32, depths & 0xffffffff, depths >> 32)
        host.numpy()[:] = [word - (1 << 32) if word >= 1 << 31 else word for word in values]
        backing = getattr(state.paged, "_tree_meta_backing", None)
        if backing is not None:
            backing[1:6].copy_(host, non_blocking=True)
        trace.tree_meta[1:6].copy_(host, non_blocking=True)
        trace._active_tree = words
        trace._active_tree_parents = unpacked_parents
        return unpacked_parents

    @staticmethod
    def _clear_verify_tree(state):
        trace = getattr(state, "verify_trace", None)
        if getattr(trace, "_active_tree", None) is not None:
            backing = getattr(state.paged, "_tree_meta_backing", None)
            if backing is not None:
                backing[1:2].zero_()
            trace.tree_meta[1:2].zero_()
            trace._active_tree = None

    def _validate_taps(self, taps, count):
        torch = _torch()
        if (not self.has_dflash2_verify or taps.shape != (count, 10240)
                or taps.dtype != torch.bfloat16 or str(taps.device) != self.device or not taps.is_contiguous()):
            raise RuntimeContractError(f"Expected contiguous BF16 tap output [{count}, 10240] on {self.device}.")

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
            from flagmega.runtime.host_staged.verify_state import flush_pending_gdn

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
        widths = range(1, self._verify_max + 1) if self._unified_small_t else (LEGACY_VERIFY_TOKENS,)
        if len(input_tokens) not in widths:
            raise RuntimeContractError("Verification input width is outside the supported window.")
        if min(input_tokens) < 0 or max(input_tokens) >= self._decode._config["vocab_size"]:
            raise RuntimeContractError("Verification requires valid vocabulary IDs.")
        return input_tokens

    def verify_into(self, logits, next_tokens_8, dflash_taps_8, draft_ids_8, state, *,
                    preseed_ids=None, on_taps=None, host_result=None,
                    tree_parents_packed=0, tree_depths_packed=0):
        """Verify a window of input IDs, including its anchor, into caller-owned outputs."""
        torch = _torch()
        with self._host_submission():
            self._require_committed(state)
            input_tokens = self._verify_input_ids(draft_ids_8)
            width = len(input_tokens)
            runtime = self.bucket_runtime(self._verify_bucket_id)
            transaction = self._verify_transaction(runtime, logits, state, width)
            host_tokens = None if host_result is None else host_result[0]
            buffers = (dflash_taps_8, next_tokens_8, host_tokens)
            validated = getattr(transaction, "_validated_buffers", (None, None, None))
            if not all(a is b for a, b in zip(buffers, validated, strict=True)):
                self._validate_taps(dflash_taps_8, width)
                if (self._verify_head is None or next_tokens_8.shape != (width,) or next_tokens_8.dtype != torch.int32
                        or str(next_tokens_8.device) != self.device or not next_tokens_8.is_contiguous()):
                    raise RuntimeContractError("Verification requires a bound SM120 head and an INT32 token output.")
                if host_tokens is not None and (
                    host_tokens.shape != (width,) or host_tokens.dtype != torch.int32
                    or host_tokens.device.type != "cpu" or not host_tokens.is_pinned()
                    or not host_tokens.is_contiguous()
                ):
                    raise RuntimeContractError("Verification host output requires contiguous pinned INT32 tokens.")
                transaction._validated_buffers = buffers
            if preseed_ids is not None:
                if not isinstance(preseed_ids, torch.Tensor):
                    preseed_ids = torch.as_tensor(preseed_ids, device="cpu")
                if preseed_ids.ndim == 1:
                    preseed_ids = preseed_ids[:, None]
                if preseed_ids.ndim != 2 or preseed_ids.shape[0] != width or preseed_ids.shape[1] > 256:
                    raise RuntimeContractError(f"Expected {width} rows of up to 256 verification seeds.")
            self._decode.ensure_kv_capacity(state, state.length + width)
            transaction.input_ids_array[:] = input_tokens
            slot = transaction.next_staging_slot()
            staged, rows = self._decode._prefill_rows(
                transaction.input_ids, state.context, transaction, width, host_slot=slot,
            )
            parents = self._set_verify_tree(state, width, tree_parents_packed, tree_depths_packed)
            with self._decode_restore_pause():
                self._restore_verify_workspace()
                self._submit_verify(runtime, state, transaction, staged, rows, dflash_taps_8)
            host_ready = None if host_result is None else host_result[1]
            # The host output event follows both the tap writes and the token copy.
            sync_host_result = host_ready is not None and on_taps is None
            taps_ready = None if sync_host_result else transaction.taps_ready
            transaction._host_result_synchronized = False
            if taps_ready is not None:
                taps_ready.record()
            if state.verify_buffers is not None:
                state.verify_buffers.pending_gdn_keep = 0
            self.ev_taps_ready = host_ready if sync_host_result else taps_ready
            state.verify_buffers = transaction
            transaction.pending = state.length, input_tokens
            transaction.tree_parents = parents
            if transaction.logits is not None:
                logits.copy_(transaction.logits)
            self._run_verify_head(transaction, staged, transaction.outputs[1], next_tokens_8, preseed_ids,
                                  host_output=None if host_result is None else host_tokens)
            ready = host_ready or taps_ready
            if ready is not None and (host_result is not None or on_taps is not None):
                ready.record()
            if sync_host_result:
                host_ready.synchronize()
                transaction._host_result_synchronized = True
            if on_taps is not None:
                if ready is not None:
                    ready.synchronize()
                on_taps(ready, dflash_taps_8)
            return next_tokens_8, dflash_taps_8

    def _verify_graph_references(self, state, transaction, staging):
        return (
            staging, transaction.logits, transaction.last_token, transaction.outputs[1],
            *self._decode._reference_tensors(state), *state.history, state.verify_trace,
        )

    def _decode_restore_pause(self):
        tail_borrow = getattr(self._decode, "_tail_borrow", None)
        return nullcontext() if tail_borrow is None else tail_borrow.decode_restore_pause()

    def _submit_verify(self, runtime, state, transaction, ids, rows, taps, *, capture_graph=True):
        from flagmega.runtime.offload.bank_capture import prebound_bank_graph, replay_prebound_bank_graph

        _, head_input = transaction.outputs
        cached = transaction.prebound_graph
        staging = transaction.packed_verify_rows
        if staging is None and getattr(runtime, "_bank_lock", None) is not None:
            staging = transaction.unpacked_verify_rows
        if staging is not None:
            references = self._verify_graph_references(state, transaction, staging)
            taps_address = taps.data_ptr()
            if (capture_graph and cached is not None and taps_address == cached[1]
                    and self._last_stream is self._cuda_stream
                    and len(references) == len(cached[0])
                    and all(a is b for a, b in zip(references, cached[0], strict=True))
                    and replay_prebound_bank_graph(runtime, cached[2])):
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
            binding = prebound_bank_graph(runtime, arguments, self._cuda_stream)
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
    def _commit_verify_prefix(state, n_keep, *, lazy_gdn=False, accept_path_packed=0):
        from flagmega.runtime.host_staged.verify_state import verify_commit_fused_960cta

        index = state.index
        ple = state.history[0] if state.history else None
        verify_commit_fused_960cta(
            state.gdn.recurrent, state.gdn.convolution, ple,
            state.paged.seq_lens, index.kv_caches if index is not None else None,
            index.seq_lens if index is not None else None, index.block_table if index is not None else None,
            None, state.verify_trace, n_keep=n_keep, pooled_ready=True,
            **({"lazy_gdn": True} if lazy_gdn else {}),
            **({"has_index": False} if index is None else {}),
            **({"has_ple": False} if ple is None else {}),
            **({"accept_path_packed": accept_path_packed, "paged": state.paged} if accept_path_packed else {}),
        )

    def commit_verify(self, n_keep, accepted_tokens, state, *, stream=None, accept_path_packed=0):
        """Advance the live state through the verified input prefix."""
        accepted = tuple(accepted_tokens)
        torch = _torch()
        with self._lock:
            transaction = state.verify_buffers
            if transaction is None or transaction.pending is None:
                raise RuntimeContractError("There is no pending verification to commit.")
            position, inputs = transaction.pending
            if (type(n_keep) is not int or not 1 <= n_keep <= len(inputs) or state.length != position
                    or len(accepted) != n_keep):
                raise RuntimeContractError("Commit does not match the pending verification prefix.")
            parents = getattr(transaction, "tree_parents", None)
            slots = (tuple((accept_path_packed >> (4 * slot)) & 15 for slot in range(n_keep))
                     if accept_path_packed else tuple(range(n_keep)))
            if (slots[0] != 0 or max(slots) >= len(inputs)
                    or (accept_path_packed and parents is None)
                    or (parents is not None and any(parents[child] != parent
                                                    for parent, child in zip(slots[:-1], slots[1:], strict=True)))
                    or accepted[:-1] != tuple(inputs[slot] for slot in slots[1:])):
                raise RuntimeContractError("Commit does not match the pending verification path.")
            active = transaction.commit_stream if stream is None else stream
            lazy_gdn = getattr(self, "_lazy_gdn_commit", False) and (
                not accept_path_packed or self.supports_lazy_tree_gdn
            )
            options = {"lazy_gdn": True} if lazy_gdn else {}
            if accept_path_packed:
                options["accept_path_packed"] = accept_path_packed
            if active is not None:
                if str(active.device) != self.device:
                    raise RuntimeContractError("Verification commit stream belongs to another device.")
                if transaction.taps_ready is not None and not getattr(transaction, "_host_result_synchronized", False):
                    active.wait_event(transaction.taps_ready)
                with torch.cuda.stream(active):
                    self._commit_verify_prefix(state, n_keep, **options)
                    if parents is not None:
                        self._clear_verify_tree(state)
                    if transaction.committed is not None:
                        transaction.committed.record()
            else:
                self._commit_verify_prefix(state, n_keep, **options)
                if parents is not None:
                    self._clear_verify_tree(state)
            transaction.pending_gdn_keep = n_keep if lazy_gdn else 0
            width = len(state.context)
            state.context[:] = (state.context + [inputs[slot] for slot in slots])[-width:] if width else []
            state.length += n_keep
            state.staged_token = state.staged_token_value = None
            transaction.commit_in_flight = True
            transaction.pending = None
            tail_borrow = getattr(getattr(self, "_decode", None), "_tail_borrow", None)
            if tail_borrow is not None and tail_borrow.workspace_restore_pending:
                tail_borrow.poll_workspace_restore(stream=self._cuda_stream)
