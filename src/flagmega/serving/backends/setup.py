# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Initialize compatible artifact entry points and staged serving resources."""

import inspect
import os
import time

from flagmega.serving.core.sampling import SamplingConfig
from flagmega.serving.engine.ragged import RaggedExecutor


class ArtifactBackendSetup:
    """Initialize compatible artifact entry points and staged serving resources."""

    def _initialize_legacy(self, cuda_graph, warmups):
        import torch

        model = self.model
        if model.result_kind not in {"tensor_state", "logits_token_state"}:
            raise ValueError("Text serving requires a token-input, logits-output paged-attention artifact")
        from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
        if not isinstance(getattr(model, "state_config", None), PagedAttentionStateConfig):
            raise ValueError("Text serving currently requires the paged-attention state ABI")
        self.capacity = model.state_config.max_sequence_length
        self.num_layers = model.state_config.num_layers
        self.state = model.create_state()
        self.input_ids = torch.zeros((1,), dtype=torch.int32, device=self.device)
        outputs = model.create_outputs()
        self.logits, self.token = outputs if model.result_kind == "logits_token_state" else (outputs, None)
        vocab = model.ir_module.metadata.get("vocab_size")
        if not isinstance(vocab, int) or tuple(self.logits.shape) != (1, vocab):
            raise ValueError("Artifact must return full vocabulary logits, not layer hidden states")
        self.vocab_size = vocab
        self._builtin_token = self.token is not None
        self._initialize_sampling()
        started = time.perf_counter()
        self._prepare()
        self.prepare_ms = (time.perf_counter() - started) * 1000
        # The first step pays the cold costs a prepare-time figure used to hide
        # (first touch of the rdata pages, lazy binding), so it is its own number.
        started = time.perf_counter()
        self._launch()
        self.synchronize()
        self.first_step_ms = (time.perf_counter() - started) * 1000
        if self.state.sequence_length != 1:
            raise ValueError("Artifact must advance the paged-attention state once per input token")
        self.reset()
        if cuda_graph:
            from flagmega.errors import RuntimeContractError
            from flagmega.runtime.hal import device_graph_cls, device_graph_ctx

            graph_cls = device_graph_cls(torch, self.device)
            graph_ctx = device_graph_ctx(torch, self.device)
            if graph_cls is None or graph_ctx is None:
                raise RuntimeContractError(f"Device {self.device!r} does not support graph capture.")
            # The capture needs a stream-local scratch binding.
            self._prepare()
            self.graph = graph_cls()
            with self._device_context(), graph_ctx(self.graph):
                self._launch()
        started = time.perf_counter()
        for _ in range(warmups):
            self.state.seq_lens.zero_()
            self._replay()
        self.reset()
        self.synchronize()
        self.warmup_ms = (time.perf_counter() - started) * 1000

    def _attach_prefill(self, prefill_model):
        import torch
        if getattr(prefill_model, "result_kind", None) != "logits_state":
            raise ValueError("Batched prefill requires a logits-output paged-attention prefill artifact")
        if getattr(prefill_model, "state_config", None) != self.model.state_config:
            raise ValueError("Prefill and decode artifacts must share one paged-attention cache ABI")
        if tuple(prefill_model.create_outputs().shape) != tuple(self.logits.shape):
            raise ValueError("Prefill and decode artifacts must return the same vocabulary logits")
        self.prefill_model = prefill_model
        self.prefill_chunk = prefill_model.num_tokens
        self.prefill_logits = prefill_model.create_outputs()
        self.prefill_ids = torch.zeros((self.prefill_chunk,), dtype=torch.int32, device=self.device)
        prefill_model.prepare(self.prefill_ids, self.state, logits=self.prefill_logits)
        prefill_model.run_into(self.prefill_logits, self.prefill_ids, self.state)
        self.synchronize()
        if self.state.sequence_length != self.prefill_chunk:
            raise ValueError("Prefill artifact must advance the paged-attention state by its chunk size")
        self.reset()

    def _initialize_sampling(self):
        import torch

        self.generator = torch.Generator(device=self.device).manual_seed(self.sampling.seed)
        if self.token is None:
            self.token = torch.empty((1,), dtype=torch.int32, device=self.device)
        self._cpu_token = torch.empty((1,), dtype=torch.int32, device="cpu",
                                      pin_memory=self.device.type == "cuda")

    def set_sampling(self, sampling: SamplingConfig):
        """Update per-request sampling settings without reloading the artifact."""
        self._require_open()
        self._validate_sampling(sampling)
        self.sampling = sampling
        if self.generator is not None:
            self.generator.manual_seed(sampling.seed)

    def _validate_sampling(self, sampling):
        from flagmega.serving.core.speculative_registry import validate_speculative_sampling

        if not isinstance(sampling, SamplingConfig):
            raise ValueError("sampling must be a SamplingConfig")
        validate_speculative_sampling(getattr(self.model, "manifest", {}), sampling)

    def _initialize_ragged(self, cuda_graph, warmups):
        started = time.perf_counter()
        self._ragged = RaggedExecutor(self.model, cuda_graph=cuda_graph)
        self.state = self._ragged.paged
        self.capacity = self.state.config.max_sequence_length
        metadata = self.model.ir_module.metadata
        state_layers = self.state.config.num_layers + sum(state.convolution.shape[0]
                                                         for state in self._ragged.recurrent.values())
        self.num_layers = metadata.get("num_layers", metadata.get("num_hidden_layers", state_layers))
        self.vocab_size = self._ragged.vocab_size
        self._history = []
        self.logits = self.token = None
        self._initialize_sampling()
        # Preserve the fallback sampling buffer when the artifact returns logits only.
        self._sampled_token = self.token
        for _ in range(warmups):
            self._ragged.run_single((0,), 0)
        self.reset()
        self.synchronize()
        self._ragged.buckets_used.clear()
        self.prepare_ms = (time.perf_counter() - started) * 1000

    def _initialize_host_staged(self, cuda_graph, warmups):
        import torch

        model = self.model
        self._host_staged = True
        self._use_cuda_graph = bool(cuda_graph)
        self._supports_token_value = "token_value" in inspect.signature(model.run_into).parameters
        self._host_decode = (
            getattr(model, "_decode", None)
            or (
                model.bucket_runtime(getattr(model, "_small_t_bucket_id", "decode"))
                if "buckets" in model.manifest
                else model
            )
        )
        self.state = model.create_state()
        self.capacity = self._host_decode._capacity
        metadata = model.ir_module.metadata
        state_layers = self.state.paged.config.num_layers + int(self.state.gdn.convolution.shape[0])
        self.num_layers = metadata.get("num_layers", metadata.get("num_hidden_layers", state_layers))
        self.input_ids = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.logits, self.token = model.create_outputs()
        self._alt_token = (
            None
            if getattr(self._host_decode, "prefers_stable_token_buffers", False)
            else torch.zeros_like(self.token)
        )
        self._token_value_on_device = None
        vocab = metadata.get("vocab_size")
        if not isinstance(vocab, int) or tuple(self.logits.shape) != (1, vocab):
            raise ValueError("Artifact must return full vocabulary logits, not layer hidden states")
        self.vocab_size = vocab
        self._builtin_token = True
        self._initialize_sampling()
        started = time.perf_counter()
        model.prepare(self.input_ids, self.state, logits=self.logits, next_token=self.token)
        # Warm up kernels once eagerly, then capture both parity phases for the ping-pong token path.
        warmup_steps = max(4, warmups) if cuda_graph else warmups
        if cuda_graph and warmup_steps > 0:
            self.input_ids.zero_()
            model.run_into(self.logits, self.token, self.input_ids, self.state, capture_graph=False)
            model.reset_state(self.state, preserve_graphs=True)
            self.token.zero_()
            self._alt_token.zero_()
            for pair in ((self.token, self._alt_token), (self._alt_token, self.token)):
                out_t, dst_t = pair
                for _ in range(4):
                    model.run_into(self.logits, dst_t, out_t, self.state, capture_graph=True)
                    out_t, dst_t = dst_t, out_t
                model.reset_state(self.state, preserve_graphs=True)
        else:
            for _ in range(warmup_steps):
                self.input_ids.zero_()
                model.run_into(self.logits, self.token, self.input_ids, self.state, capture_graph=False)
            model.reset_state(self.state, preserve_graphs=False)
        prefill_into = getattr(model, "prefill_into", None)
        if (
            warmups > 0
            and self.capacity >= 2
            and callable(prefill_into)
            and not getattr(model, "prefill_chunk_sizes", ())
        ):
            warmup_lengths = [2]
            shape_bucket = getattr(model, "manifest", {}).get("shape_bucket", {})
            for bucket in shape_bucket.get("buckets", ()):
                bounds = bucket.get("ranges", {}).get("tokens")
                if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                    lo = int(bounds[0])
                    if 2 < lo <= min(self.capacity, 512) and lo not in warmup_lengths:
                        warmup_lengths.append(lo)
            prev_disable = os.environ.get("FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT")
            os.environ["FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT"] = "1"
            try:
                for length in warmup_lengths:
                    prefill_into(self.logits, self.token, (0,) * length, self.state)
                    model.reset_state(self.state, preserve_graphs=True)
            finally:
                if prev_disable is None:
                    os.environ.pop("FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT", None)
                else:
                    os.environ["FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT"] = prev_disable
            tail_borrow = getattr(self._host_decode, "_tail_borrow", None)
            if tail_borrow is not None:
                tail_borrow.finish_workspace_restore()
        self.synchronize()
        self.prepare_ms = (time.perf_counter() - started) * 1000

    def _load_speculative_session(self, *, warmup):
        descriptor = getattr(self.model, "manifest", {}).get("speculative_decoding")
        if descriptor is None:
            return
        from flagmega.serving.core.speculative_registry import load_registered_speculative_session

        self.speculative_session = load_registered_speculative_session(self, descriptor, warmup=warmup)
