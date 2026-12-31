# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Append, prefill, sample and reset requests on a loaded runtime."""


from contextlib import nullcontext

from flagmega.serving.core.sampling import sample_logits


class ArtifactBackendRequests:
    """Append, prefill, sample and reset requests on a loaded runtime."""

    def _prefill_chunks(self, prompt_tokens):
        """Append an uncached prompt: whole chunks, then one-token steps for the tail."""
        import torch

        self._require_open()
        prompt = tuple(prompt_tokens)
        if any(isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < self.vocab_size
               for t in prompt):
            raise ValueError("Token ID is outside the artifact vocabulary")
        if self.length != 0:
            raise ValueError("Batched prefill requires an empty cache; reset the conversation")
        step = self.prefill_chunk
        if len(prompt) > self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        chunks = len(prompt) // step
        for start in range(0, chunks * step, step):
            self.prefill_ids.copy_(torch.tensor(prompt[start:start + step], dtype=torch.int32,
                                                device=self.device))
            self.prefill_model.run_into(self.prefill_logits, self.prefill_ids, self.state)
            self.length += step
        if chunks:
            self.logits.copy_(self.prefill_logits)
            self._greedy_token()
            self._has_logits = True
        for token in prompt[chunks * step:]:
            self.append(token)

    def _greedy_token(self):
        if self.sampling.temperature == 0:
            self.token.copy_(self.logits.argmax(dim=-1))

    def _prepare(self):
        with self._device_context():
            self._prepare_on_device()

    def _device_context(self):
        import torch

        from flagmega.runtime.hal import device_context

        return device_context(torch, self.device)

    def _prepare_on_device(self):
        if self._builtin_token:
            self.model.prepare(self.input_ids, self.state, logits=self.logits, next_token=self.token)
        else:
            self.model.prepare(self.input_ids, self.state, output=self.logits)

    def _launch(self):
        with self._device_context():
            self._launch_on_device()

    def _launch_on_device(self):
        if self._builtin_token:
            self.model.run_into(self.logits, self.token, self.input_ids, self.state)
        else:
            self.model.run_into(self.logits, self.input_ids, self.state)
        if not self._builtin_token:
            self._greedy_token()

    def _replay(self):
        with self._device_context():
            if self.graph is None:
                self._launch()
            else:
                self.graph.replay()

    def append(self, token):
        import torch
        self._require_open()
        if self._ragged is not None:
            self.prefill((token,))
            return
        if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < self.vocab_size:
            raise ValueError("Token ID is outside the artifact vocabulary")
        if self.length >= self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        if self._host_staged:
            use_ping_pong = (
                self._alt_token is not None
                and self._token_value_on_device is not None
                and self._token_value_on_device == token
            )
            self._token_value_on_device = None
            if use_ping_pong:
                input_buf, output_buf = self.token, self._alt_token
                # Non-bank multi-bucket submission must see the original caller
                # so it can join its work back to the stream that samples the token.
                model_stream = (
                    getattr(self._host_decode, "_bank_stream", None)
                    if self.sampling.temperature == 0 and self._use_cuda_graph else None
                )
                from flagmega.runtime.hal import device_namespace

                namespace = device_namespace(torch, self.device) if model_stream is not None else None
                stream_ctx = namespace.stream(model_stream) if namespace is not None else nullcontext()
                with stream_ctx:
                    if self._supports_token_value:
                        self.model.run_into(self.logits, output_buf, input_buf, self.state,
                                            capture_graph=self._use_cuda_graph, token_value=token)
                    else:
                        self.model.run_into(self.logits, output_buf, input_buf, self.state,
                                            capture_graph=self._use_cuda_graph)
                self.token, self._alt_token = output_buf, input_buf
            else:
                self.input_ids.fill_(token)
                if self._supports_token_value:
                    self.model.run_into(self.logits, self.token, self.input_ids, self.state,
                                        capture_graph=self._use_cuda_graph, token_value=token)
                else:
                    self.model.run_into(self.logits, self.token, self.input_ids, self.state,
                                        capture_graph=self._use_cuda_graph)
            self._history.append(token)
            self.length = self.state.length
            self._has_logits = True
            return
        self.input_ids.fill_(token)
        self._replay()
        self.length += 1
        self._has_logits = True

    def prefill(self, prompt_tokens):
        """Consume a suffix using the artifact's available token intervals."""
        if self.prefill_model is not None:
            self._prefill_chunks(prompt_tokens)
            return
        self._require_open()
        if self._host_staged:
            tokens = tuple(prompt_tokens)
            if any(type(token) is not int or not 0 <= token < self.vocab_size for token in tokens):
                raise ValueError("Token ID is outside the artifact vocabulary")
            if self.length + len(tokens) > self.capacity:
                raise ValueError("Context capacity exhausted; reset the conversation")
            if not tokens:
                return
            prefill_into = getattr(self.model, "prefill_into", None)
            if callable(prefill_into) and len(tokens) >= 2:
                import inspect

                self._token_value_on_device = None
                if "capture_graph" in inspect.signature(prefill_into).parameters:
                    prefill_into(
                        self.logits, self.token, tokens, self.state,
                        capture_graph=self._use_cuda_graph,
                    )
                else:
                    prefill_into(self.logits, self.token, tokens, self.state)
                self._history.extend(tokens)
                self.length = self.state.length
                self._has_logits = True
                return
            for token in tokens:
                self.append(token)
            return
        if self._ragged is None:
            for token in prompt_tokens:
                self.append(token)
            return
        tokens = tuple(prompt_tokens)
        if any(type(token) is not int or not 0 <= token < self.vocab_size for token in tokens):
            raise ValueError("Token ID is outside the artifact vocabulary")
        if self.length + len(tokens) > self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        if not tokens:
            return
        budget = self._ragged.max_batched_tokens
        for start in range(0, len(tokens), budget):
            chunk = tokens[start:start + budget]
            self.logits, greedy = self._ragged.run_single(chunk, self.length)
            self._history.extend(chunk)
            self.length += len(chunk)
        if greedy is None and self.sampling.temperature == 0:
            self._sampled_token.copy_(self.logits.argmax(dim=-1))
        self.token = self._sampled_token if greedy is None else greedy
        self._has_logits = True

    def sample(self):
        self._require_open()
        if not self._has_logits:
            raise ValueError("Sampling requires logits from the current prefix")
        if self._host_staged and self.sampling.temperature == 0:
            value = int(self.model.read_next_token(self.token, self.state))
            self._token_value_on_device = value
            return value
        if self.sampling.temperature != 0:
            self.token.copy_(sample_logits(self.logits, self.sampling, generator=self.generator))
        self._cpu_token.copy_(self.token, non_blocking=self.device.type == "cuda")
        self.synchronize()
        return int(self._cpu_token.item())

    def rewind(self, length):
        self._require_open()
        if not 0 <= length <= self.length:
            raise ValueError("Cannot rewind beyond the cached prefix")
        if self._host_staged:
            if length == self.length:
                self._has_logits = False
                return
            history = tuple(self._history[:length])
            self.reset()
            if history:
                self.prefill(history)
            self._has_logits = False
            return
        if self._ragged is None:
            self.state.seq_lens.fill_(length)
        elif self._ragged.recurrent and 0 < length < self.length:
            history = tuple(self._history[:length])
            self.reset()
            self.prefill(history)
        else:
            del self._history[length:]
        self.length = length
        self._has_logits = False

    def snapshot_prefix(self, *, speculative):
        target = self.model.snapshot_prefix(self.state)
        draft = self.speculative_session.drafter.snapshot_prefix() if speculative else None
        return target, draft

    def restore_prefix(self, snapshot, tokens, *, speculative):
        target, draft = snapshot
        if target.length != len(tokens) or speculative != (draft is not None):
            raise ValueError("Prefix checkpoint disagrees with the cached tokens or generation mode.")
        self.model.restore_prefix(self.state, target)
        if draft is not None:
            self.speculative_session.drafter.restore_prefix(draft)
        self.retain_speculative_prefix(tokens)

    def retain_speculative_prefix(self, tokens):
        if self.state.length != len(tokens):
            raise ValueError("Committed backend state does not match the retained prefix.")
        self._history[:] = tokens
        self.length = self.state.length
        self._token_value_on_device = None
        self._has_logits = False

    def reset(self):
        self._require_open()
        if self._host_staged:
            if self.speculative_session is None:
                self.model.reset_state(self.state, preserve_graphs=self._use_cuda_graph)
            else:
                self.speculative_session.reset(self.state, preserve_graphs=self._use_cuda_graph)
            self._history.clear()
            self._token_value_on_device = None
            self.length = 0
            self._has_logits = False
            return
        if self._ragged is not None:
            self._ragged.synchronize()
        self.state.kv_caches.zero_()
        if self._ragged is None:
            self.state.seq_lens.zero_()
            self.state.slot_mapping.zero_()
        else:
            self._history.clear()
        self.length = 0
        self._has_logits = False

    def synchronize(self):
        if self.device.type != "cpu":
            import torch

            from flagmega.runtime.hal import device_namespace

            namespace = device_namespace(torch, self.device)
            if namespace is not None:
                namespace.current_stream(self.device).synchronize()
