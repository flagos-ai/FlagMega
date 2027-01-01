# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dispatch host-staged decode, prefill and transactional verification."""

from contextlib import contextmanager

from flagmega.errors import RuntimeContractError
from flagmega.ir.schemas.shape_bucket import SPECULATIVE_VERIFY_ROLE
from flagmega.ir.schemas.states.speculative_verify import (
    LEGACY_VERIFY_TOKENS,
    MAX_SMALL_T,
    is_transactional_verify,
)
from flagmega.runtime.core.tensor_abi import _torch
from flagmega.runtime.hal import device_namespace, stream_handle
from flagmega.runtime.host_staged.base import HostStagedRuntimeBase
from flagmega.runtime.host_staged.prefill import HostBucketPrefill
from flagmega.runtime.host_staged.verify import HostBucketVerify
from flagmega.runtime.host_staged.workspace_borrow import HostStagedWorkspaceBorrow
from flagmega.runtime.programs.multi_bucket_runtime import MultiBucketCallGraphRuntime


class HostStagedMultiBucketRuntime(
    HostStagedRuntimeBase, HostBucketPrefill, HostBucketVerify, HostStagedWorkspaceBorrow, MultiBucketCallGraphRuntime
):
    """Stage a causal prompt and hand the same state to the decode graph."""

    _supports_prefill_workspace_borrow = True

    def __init__(self, artifact, manifest, ir_module, abi, buckets):
        super().__init__(artifact, manifest, ir_module, abi, buckets)
        small = self._descriptors.get(self._small_t_bucket_id, {})
        low, high = small.get("ranges", {}).get("tokens", (0, 0))
        verify_ids = tuple(spec.id for spec in self._specs if getattr(spec, "role", None) == SPECULATIVE_VERIFY_ROLE)
        self._verify_bucket_id = verify_ids[0] if len(verify_ids) == 1 else None
        self._unified_small_t = self._verify_bucket_id is not None and self._small_t_bucket_id == self._verify_bucket_id
        valid_small_modes = {"cuda_graph"} if self._unified_small_t else {"cuda_graph", "eager_static"}
        if (set(small.get("ranges", {})) != {"tokens"} or low != 1
                or small.get("execution_mode") not in valid_small_modes
                or (not self._unified_small_t and high != 1)):
            raise RuntimeContractError(
                "Host staging requires a small-token graph and a contiguous prefill interval."
            )
        self._small_t_max = high
        self._verify_max = LEGACY_VERIFY_TOKENS
        if verify_ids:
            desc = self._descriptors.get(self._verify_bucket_id, {})
            bounds = desc.get("ranges", {}).get("tokens")
            expected = (LEGACY_VERIFY_TOKENS, LEGACY_VERIFY_TOKENS)
            if (self._verify_bucket_id is None or desc.get("execution_mode") != "cuda_graph"
                    or set(desc.get("ranges", {})) != {"tokens"}
                    or (not self._unified_small_t and tuple(bounds) != expected)
                    or (self._unified_small_t and (
                        not LEGACY_VERIFY_TOKENS <= high <= MAX_SMALL_T
                        or desc.get("runtime_dim_symbols") != ["tokens"]
                    ))
                    or not is_transactional_verify(self.bucket_runtime(self._verify_bucket_id).ir_module.metadata)):
                raise RuntimeContractError(
                    "Speculation requires a transactional CUDA Graph bucket covering eight tokens."
                )
            verify_runtime = self.bucket_runtime(self._verify_bucket_id)
            verify_runtime._pin_graph_stream = True
            verify_runtime._keep_captured_graph = True
            self._verify_max = bounds[1]
        self._verify_head = None
        self._verify_logits = None
        self.ev_taps_ready = None
        self._helper_cubin_bundle = None
        self._helper_cubin_bundle_loaded = False
        prefill_ids = sorted(
            (bucket for bucket in self.bucket_ids if bucket != self._small_t_bucket_id and bucket not in verify_ids),
            key=lambda bucket: self._descriptors[bucket]["ranges"]["tokens"][0],
        )
        expected_start = high + 1
        for bucket in prefill_ids:
            desc = self._descriptors[bucket]
            lo, hi = desc["ranges"]["tokens"]
            if (desc["runtime_dim_symbols"] != ["tokens"]
                    or desc["execution_mode"] != "eager_dynamic"
                    or lo != expected_start or hi < lo):
                raise RuntimeContractError(
                    "Host staging requires a small-token graph and a contiguous prefill interval."
                )
            expected_start = hi + 1
        self._prefill_bucket_ids = tuple(prefill_ids)
        if not prefill_ids:
            raise RuntimeContractError("Host staging requires at least one prefill bucket.")
        adapter_id = manifest["anchor_bucket_id"] if self._unified_small_t else self._small_t_bucket_id
        self._decode = self.bucket_runtime(adapter_id)
        verify_ir = (
            self.bucket_runtime(self._verify_bucket_id).ir_module
            if self._verify_bucket_id is not None
            else None
        )
        verify_points = getattr(verify_ir, "selection_points", ()) if verify_ir is not None else ()
        verify_sel_map = (
            {s.point_id: s.candidate_id for s in getattr(verify_ir, "selections", ())}
            if verify_ir is not None
            else {}
        )
        self._lazy_gdn_commit = (
            self._unified_small_t
            and verify_ir is not None
            and verify_ir.metadata.get("sm120_lazy_gdn_commit", False) is True
            and (
                not verify_points
                or any(
                    bool(cand.parameters.get("lazy_gdn_commit"))
                    for pt in verify_points
                    for cand in pt.candidates
                    if cand.id == verify_sel_map.get(pt.id)
                )
            )
        )
        if self._unified_small_t and hasattr(self._decode, "_paged_config"):
            small_runtime = self.bucket_runtime(self._small_t_bucket_id)
            small_runtime._paged_config = self._decode._paged_config
            small_runtime._index_config = self._decode._index_config
        self.max_prefill_tokens = self._descriptors[self._prefill_bucket_ids[-1]]["ranges"]["tokens"][1]

    def load(self, device="cuda:0"):
        super().load(device=device)
        self._auto_bind_verify_head()
        return self

    def _auto_bind_verify_head(self):
        if (not self.has_dflash2_verify or self._verify_head is not None
                or self._readonly is None or not str(self.device).startswith("cuda")):
            return
        try:
            codes, scales = self.verify_head_weights()
        except (RuntimeContractError, AttributeError, KeyError):
            return
        if codes.device.type != "cuda" or codes.shape[1] % 64 != 0:
            return
        from flagmega.runtime.host_staged.verify_head import (
            bind_q8_verify_head,
            bind_sm120_dp4a3_verify_head,
        )

        metadata = self._decode.ir_module.metadata
        if metadata.get("int8_head_bit_planes") == "dp4a_3_3_2" and codes.shape[1] % 1024 == 0:
            head, compute_logits = bind_sm120_dp4a3_verify_head(codes, scales, max_tokens=self._verify_max)
        else:
            head, compute_logits = bind_q8_verify_head(codes, scales, max_tokens=self._verify_max)
        self.bind_verify_head(head, compute_logits=compute_logits)

    def create_state(self):
        return self._decode.create_state()

    def run_cli_steps(self, step_inputs):
        return self._decode.run_cli_steps(step_inputs, owner=self)

    @property
    def has_dflash2_verify(self):
        return self._verify_bucket_id is not None

    @property
    def has_speculative_verify(self):
        return self.has_dflash2_verify

    @property
    def supports_adaptive_verify(self):
        return self._unified_small_t

    @property
    def cpu_cold_enabled(self):
        return False

    @property
    def off_card_expert_fraction(self):
        runtime = self.bucket_runtime(self._small_t_bucket_id)
        bank = getattr(runtime, "_expert_bank", None)
        resident = getattr(runtime, "_resident_expert_count", None)
        if bank is None or bank.nvfp4 is None or resident is None:
            return 0.0
        borrow = getattr(runtime, "_tail_borrow", None)
        borrowed = 0 if borrow is None else borrow.active_borrowed_slots
        total = bank.nvfp4.num_layers * bank.nvfp4.num_experts
        return 1.0 - (resident - borrowed) / total

    def bind_verify_head(self, head, compute_logits=None):
        """Bind the SM120 head launcher to this artifact's shared readonly image."""
        self._verify_head = head
        self._verify_logits = compute_logits

    def _get_helper_cubin_bundle(self):
        if not self._helper_cubin_bundle_loaded:
            from flagmega.runtime.backends.triton.precompiled import PrecompiledCubinBundle

            self._helper_cubin_bundle = PrecompiledCubinBundle.load_if_present(self.artifact)
            self._helper_cubin_bundle_loaded = True
        return self._helper_cubin_bundle

    def _release_resources(self):
        self._verify_head = None
        self._verify_logits = None
        self.ev_taps_ready = None
        if self._helper_cubin_bundle is not None:
            self._helper_cubin_bundle.close()
            self._helper_cubin_bundle = None
        self._helper_cubin_bundle_loaded = False
        super()._release_resources()

    def verify_head_weights(self):
        """View the DP4A head codes and scales in the shared readonly allocation."""
        torch = _torch()
        metadata = self._decode.ir_module.metadata
        head_key = metadata.get("dflash_head_key")
        if not head_key or metadata.get("int8_head_weight_layout") != "int8_dp4a_3_3_2":
            raise RuntimeContractError("Verification requires a DP4A 3+3+2 packed head.")
        vocab, hidden = self._decode._config["vocab_size"], metadata["hidden_size"]
        buffers = self._decode.buffer_plan.buffers
        tensors = []
        for field, dtype, width in (("codes", "uint8", hidden), ("scales", "float16", hidden // 32)):
            key = f"{head_key}.{field}"
            shape = (vocab, width)
            matches = [buf for buf in buffers
                       if (buf.weight_key == key or (buf.weight_key or "").startswith(f"{key}.reshard."))
                       and buf.storage == "rdata"
                       and buf.alias is None and buf.shape == shape and buf.strides == (width, 1)
                       and buf.dtype.value == dtype]
            if len(matches) != 1:
                raise RuntimeContractError(f"Expected one readonly head tensor {key!r} with shape {shape} and {dtype}.")
            buffer, = matches
            tensors.append(self._readonly.tensor.narrow(0, buffer.offset, buffer.mem_span.nbytes)
                           .view(getattr(torch, dtype)).view(shape))
        return tuple(tensors)

    @property
    def context_capacity(self):
        return self._decode._capacity

    def gather_token_embeddings(self, tokens, *, out=None):
        """Read selected host-backed token embeddings as BF16 rows."""
        torch = _torch()
        table, descriptor = self._decode._staged_rows[-1]
        tokens = torch.as_tensor(tokens, dtype=torch.int64, device="cpu").reshape(-1)
        rows = (torch.empty((tokens.numel(), descriptor["host_shape"][1]), dtype=torch.bfloat16)
                if out is None else out)
        table.gather_batch_into(tokens, (), rows)
        return rows

    def gather_token_embedding_into(self, token, destination):
        """Copy one host token embedding into a writable byte view."""
        if type(token) is not int or not 0 <= token < self._decode._config["vocab_size"]:
            raise RuntimeContractError("Expected one valid host token ID.")
        table, _ = self._decode._staged_rows[-1]
        table.gather_anchor_into(token, destination)


    @property
    def prefix_checkpoint_interval(self):
        """Bound replay while using the same prefill partition on cold and cached requests."""
        required = getattr(self._decode, "required_prefill_chunk_size", None)
        return required if required is not None else min(512, self.max_prefill_tokens)

    @property
    def prefill_checkpoint_block_sizes(self):
        required = getattr(self._decode, "required_prefill_chunk_size", None)
        if required is not None:
            return (required,)
        short_prefill = self._descriptors[self._prefill_bucket_ids[0]]["ranges"]["tokens"][1]
        return (
            self.max_prefill_tokens, self.max_prefill_tokens // 2,
            min(2048, short_prefill), self.prefix_checkpoint_interval,
        )

    def snapshot_prefix(self, state):
        with self._host_submission():
            self._require_committed(state)
            self._flush_verify_gdn(state)
            return self._decode.snapshot_prefix(state)

    def restore_prefix(self, state, prefix):
        with self._host_submission():
            self._require_committed(state)
            self._flush_verify_gdn(state)
            self._decode.restore_prefix(state, prefix)

    def reset_state(self, state, *, preserve_graphs=False):
        with self._host_submission():
            transaction = getattr(state, "verify_buffers", None)
            if transaction is not None:
                transaction.wait_for_commit(self._cuda_stream)
                self._flush_verify_gdn(state)
            tail_borrow = getattr(self._decode, "_tail_borrow", None)
            if tail_borrow is not None:
                tail_borrow.finish_workspace_restore(restore_clock=True)
            self._decode.reset_state(state, preserve_graphs=preserve_graphs)
            if transaction is not None:
                transaction.pending = None
            if self._unified_small_t and not preserve_graphs:
                self.bucket_runtime(self._small_t_bucket_id)._clear_step_graphs()
                state.verify_transactions.clear()
                state.verify_buffers = None

    @contextmanager
    def _host_submission(self):
        from flagmega.runtime.backends.triton.precompiled import bind_cubin_bundle

        with self._lock:
            self._require_loaded()
            with bind_cubin_bundle(self._get_helper_cubin_bundle()):
                if self._cuda_stream is None:
                    yield
                    return
                torch = _torch()
                namespace = device_namespace(torch, self.device)
                if namespace is None:
                    yield
                    return
                caller = namespace.current_stream(self.device)
                if stream_handle(caller) == stream_handle(self._cuda_stream):
                    yield
                    return
                if not caller.query():
                    self._cuda_stream.wait_stream(caller)
                try:
                    with namespace.stream(self._cuda_stream):
                        yield
                finally:
                    caller.wait_stream(self._cuda_stream)

    def prepare(self, input_ids, state, *, logits=None, next_token=None):
        with self._host_submission():
            self._require_committed(state)
            self._flush_verify_gdn(state)
            if not self._unified_small_t:
                self._decode.prepare(input_ids, state, logits=logits, next_token=next_token)
            self._mark_prepared()
        return self

    def run_into(self, logits, next_token, input_ids, state, *, stream=None, capture_graph=True,
                 token_value=None, require_logits=True):
        if stream is not None:
            raise RuntimeContractError("Host staging uses the current PyTorch device stream.")
        with self._host_submission():
            self._require_committed(state)
            if self._unified_small_t:
                token = self._decode._validate_step(input_ids, state, logits, next_token, token_value=token_value)
                host_ids = _torch().tensor([token], dtype=_torch().int64, device="cpu")
                self._prefill_via_verify(logits, next_token, host_ids, state,
                                         require_logits=require_logits, capture_graph=capture_graph)
                return
            self._flush_verify_gdn(state)
            with self._decode_restore_pause():
                tail_borrow = getattr(self._decode, "_tail_borrow", None)
                if tail_borrow is not None:
                    tail_borrow.poll_workspace_restore(
                        stream=getattr(self._decode, "_bank_stream", None) or self._cuda_stream,
                    )
                if not self._decode.prepared:
                    self._decode.prepare(input_ids, state, logits=logits, next_token=next_token)
                self._decode.run_into(
                    logits, next_token, input_ids, state, capture_graph=capture_graph, token_value=token_value,
                )
            self.last_bucket_id = self._small_t_bucket_id
            self._mark_prepared()
