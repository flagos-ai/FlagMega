# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-visible greedy generation with adaptive speculative verification."""

import os
from contextlib import nullcontext, suppress
from inspect import Parameter, signature
from time import perf_counter_ns

import torch

from flagmega.errors import RuntimeContractError
from flagmega.io.checkpoint_storage import SafetensorsStorage
from flagmega.ir.schemas.states.speculative_verify import LEGACY_VERIFY_TOKENS
from flagmega.runtime.hal import device_hal_for_device
from flagmega.serving.speculative.compiled_drafter import (
    CompiledDFlash2DrafterRuntime,
    is_compiled_dflash2_artifact,
)
from flagmega.serving.speculative.draft_policy import DraftPolicy, adaptive_window_enabled

_WARMUP_LAUNCHES_PER_WIDTH = 3


def longest_greedy_prefix(draft, verified):
    """Count consecutive proposals that agree with the target predictions."""
    for index, token in enumerate(draft):
        if token != verified[index]:
            return index
    return len(draft)


def _pack_slots(slots):
    return sum(slot << (4 * i) for i, slot in enumerate(slots))


def _walk_verified_tree(draft, parents, verified):
    children = {}
    for slot, (parent, token) in enumerate(zip(parents, draft, strict=True), 1):
        children[parent, token] = slot
    slots = [0]
    tokens = []
    while True:
        current = slots[-1]
        token = int(verified[current])
        tokens.append(token)
        child = children.get((current, token))
        if child is None:
            return tokens, slots
        slots.append(child)


def _emit_verified_tokens(tokens, on_token):
    if on_token is not None:
        for end, token in enumerate(tokens, start=1):
            if on_token(token):
                return tokens[:end], True
    return tokens, False


def _requires_taps_callback(verify_into):
    with suppress(TypeError, ValueError):
        callback = signature(verify_into).parameters.get("on_taps")
        return callback is not None and callback.default is Parameter.empty
    return False


class DFlash2SpeculativeSession:
    """Couple one target state to one drafter ring and reusable output buffers."""

    method = "dflash2"

    @classmethod
    def load(cls, target_runtime, checkpoint, *, draft_vocab_path=None, target_head_path=None, max_context=4096):
        """Load the drafter with staged embeddings and the target's available head representation."""
        if not target_runtime.has_dflash2_verify:
            raise RuntimeContractError("The target artifact has no speculative verification bucket.")
        metadata = target_runtime.ir_module.metadata
        def load_dense_head():
            if target_head_path is None:
                storage = SafetensorsStorage(metadata["checkpoint_path"])
                return storage.load_tensor(metadata["dflash_head_key"])
            from safetensors import safe_open

            with safe_open(str(target_head_path), framework="pt", device="cpu") as storage:
                return storage.get_tensor(metadata["dflash_head_key"])
        if not is_compiled_dflash2_artifact(checkpoint):
            raise RuntimeContractError(
                f"Expected compiled DFlash2 drafter artifacts ('commit/' and 'draft/') under {checkpoint}."
            )
        packed_head = getattr(target_runtime, "verify_head_weights", None) if target_head_path is None else None
        drafter = CompiledDFlash2DrafterRuntime.load(
            checkpoint, None, load_dense_head, draft_vocab_path=draft_vocab_path, device=target_runtime.device,
            verify_head_weights=packed_head,
            host_embedding=target_runtime.gather_token_embeddings,
        )
        expected_taps = tuple(metadata.get("dflash_tap_layers", ()))
        if expected_taps and expected_taps not in (
            tuple(drafter.tap_layers),
            tuple(layer + 1 for layer in drafter.tap_layers),
        ):
            raise RuntimeContractError("The target tap layers differ from the drafter artifact.")
        session = cls(target_runtime, drafter, max_context=max_context)
        if hasattr(drafter, "bind_verify_taps"):
            for _, taps in session._verify_outputs.values():
                drafter.bind_verify_taps(taps)
        return session

    def __init__(self, target_runtime, drafter_runtime, *, max_context=4096):
        if not target_runtime.has_dflash2_verify:
            raise RuntimeContractError("The target artifact has no speculative verification bucket.")
        if type(max_context) is not int or max_context < 1:
            raise ValueError("max_context must be a positive integer.")
        self.target = target_runtime
        self._requires_taps_callback = _requires_taps_callback(getattr(target_runtime, "verify_into", None))
        self.drafter = drafter_runtime
        self.max_context = max_context
        self.logits, self.first_token = target_runtime.create_outputs()
        device = self.first_token.device
        self._hal = device_hal_for_device(torch, device)
        max_width = int(getattr(drafter_runtime, "block_size", LEGACY_VERIFY_TOKENS))
        if getattr(drafter_runtime, "sample_from_anchor", False):
            max_width += 1
        self._window = int(getattr(drafter_runtime, "window", 2048))
        tap_width = int(
            getattr(drafter_runtime, "tap_width", 0)
            or (
                getattr(drafter_runtime, "hidden_size", 2048)
                * len(getattr(drafter_runtime, "tap_layers", (0, 1, 2, 3, 4)))
            )
        )
        self.adaptive_window = adaptive_window_enabled(target_runtime)
        self.policy = DraftPolicy(max_width=max_width) if self.adaptive_window else None
        if self.policy is not None:
            max_width = self.policy.limit_width(max_width, context_len=0)
        self._max_width = max_width
        configure_head = getattr(drafter_runtime, "set_max_verify_width", None)
        if configure_head is not None:
            configure_head(max_width)
        self.tree_verify = (
            self.adaptive_window and os.environ.get("FLAGMEGA_DSPARK_TREE_VERIFY") == "1"
            and getattr(target_runtime, "supports_tree_verify", False)
            and getattr(drafter_runtime, "enable_tree", lambda: False)()
        )
        self.verified = torch.empty(max_width, dtype=torch.int32, device=device)
        self.taps = torch.empty((max_width, tap_width), dtype=torch.bfloat16, device=device)
        # The prefill graph key includes the tap output address.
        self._prompt_taps = self.taps.new_empty((min(self.max_context, self._window), tap_width))
        self._verify_outputs = {max_width: (self.verified, self.taps)}
        if self.adaptive_window:
            self._verify_outputs.update({
                width: (self.verified[:width], self.taps[:width]) for width in range(1, max_width)
            })
        self._verified_host = {}
        self._verified_ready = self._hal.create_event()
        if self._verified_ready is not None:
            host = torch.empty(max_width, dtype=torch.int32, device="cpu", pin_memory=True)
            values = host.numpy()
            self._verified_host = {width: (host[:width], values[:width]) for width in self._verify_outputs}
        self.target_commit_stream = self._hal.create_stream(device)

    def reset(self, state, *, preserve_graphs=True):
        self.target.reset_state(state, preserve_graphs=preserve_graphs)
        self.drafter.reset()
        if self.policy is not None:
            self.policy.on_new_request()

    def supports_length(self, prompt_length, output_length):
        final_length = prompt_length + output_length - 1
        lookahead = self._max_width - 1 if output_length > 1 and not self.adaptive_window else 0
        return final_length <= self.max_context and final_length + lookahead <= self.target.context_capacity

    def warmup(self, state, prompt=(0, 0)):
        """Prepare verification widths without carrying the warmup state into a request."""
        width = self._max_width
        if self.policy is not None:
            width = self.policy.limit_width(width, context_len=len(prompt))
        steps = _WARMUP_LAUNCHES_PER_WIDTH * sum(range(1, width + 1))
        if not self.supports_length(len(prompt), steps + 1):
            return
        try:
            self.generate(prompt, state, gen_len=steps + 1, warmup_windows=True)
        finally:
            self.reset(state)

    def _prefill(self, prompt_tokens, state, *, require_logits=False):
        prompt = torch.as_tensor(prompt_tokens, device="cpu")
        if prompt.ndim != 1 or not prompt.numel() or state.length + prompt.numel() > self.max_context:
            raise ValueError("Expected a nonempty one-dimensional prompt within max_context.")
        if self.policy is not None:
            self.policy.on_new_request()
        count = min(prompt.numel(), self._window)
        if state.length and prompt.numel() > self._window:
            # Only the new window's tail is available, so it starts after the old draft cache.
            self.drafter.reset()
        taps = self._prompt_taps[:count]
        self.target.prefill_into(
            self.logits, self.first_token, prompt, state, dflash_taps_out=taps, require_logits=require_logits,
        )
        first = self.target.read_next_token(self.first_token, state)
        visible_at = perf_counter_ns()
        self.drafter.note_prompt(prompt)
        self.drafter.commit_taps(taps, state.length - len(taps))
        self._stage_anchor(first)
        if self.policy is not None:
            fraction = getattr(self.target, "off_card_expert_fraction", 0.0)
            self.policy.on_context_change(
                state.length, fraction, cpu_cold_enabled=getattr(self.target, "cpu_cold_enabled", False),
            )
        return first, visible_at

    def _stage_anchor(self, anchor):
        if hasattr(self.drafter, "stage_anchor"):
            if hasattr(self.target, "gather_token_embedding_into"):
                self.drafter.stage_anchor(anchor, gather_row_into=self.target.gather_token_embedding_into)
            elif hasattr(self.target, "gather_token_embeddings"):
                self.drafter.stage_anchor(anchor, self.target.gather_token_embeddings)

    def _draft_with_pending_commit(self, draft, anchor, position, pending, state, observation):
        options = {"defer_anchor": True} if getattr(self.drafter, "defer_anchor_admission", False) else {}
        if pending is None:
            return draft(anchor, position, **options)

        def commit():
            nonlocal pending
            (tokens, path), pending = pending, None
            self.target.commit_verify(
                len(tokens), tokens, state, stream=self.target_commit_stream,
                **({"accept_path_packed": path} if path else {}),
            )

        try:
            def queued():
                commit()
                if observation is not None:
                    self.policy.observe(*observation)

            return draft(anchor, position, on_queued=queued, **options)
        finally:
            # Leave the verified prefix committed if a draft fails before launch.
            if pending is not None:
                commit()

    def _select_verify_window(self, draft, confidences, limit, warmup_windows, rounds, position=0):
        if warmup_windows and rounds < _WARMUP_LAUNCHES_PER_WIDTH * limit:
            width = 1 + rounds // _WARMUP_LAUNCHES_PER_WIDTH
            return draft[:width - 1], None, None, True
        if self.tree_verify and draft:
            chosen, parents, depths = self.policy.choose_tree(
                draft, confidences, *self.drafter.tree_candidates(), limit,
            )
            if parents == list(range(len(chosen))):
                return chosen, None, None, False
            align = 64 if getattr(self.target, "supports_fp32_tree_attention", False) else 32
            if position % align + len(chosen) + 1 <= align:
                return chosen, parents, depths, False
        return draft[:self.policy.choose(confidences, limit) - 1], None, None, False

    def _accepted_draft(self, draft, tree_parents, verified, remaining):
        if tree_parents is None:
            accepted = longest_greedy_prefix(draft, verified)
            tokens = [*draft[:accepted], int(verified[accepted])][:remaining]
            return tokens, range(len(tokens)), accepted
        tokens, slots = _walk_verified_tree(draft, tree_parents, verified)
        return tokens[:remaining], slots, len(slots) - 1

    def _verify_target(self, width, draft, state, options):
        output, taps = self._verify_outputs[width]
        host = self._verified_host.get(width)
        taps_ready = None
        if host is not None:
            taps_ready = self._verified_ready
            options["host_result"] = (host[0], self._verified_ready)
        if self._requires_taps_callback:
            # Legacy targets publish the event through a required callback.
            # Commit the taps only after the accepted prefix has been chosen.
            def mark_taps_ready(event, _taps):
                nonlocal taps_ready
                taps_ready = event

            options["on_taps"] = mark_taps_ready
        verified, _ = self.target.verify_into(self.logits, output, taps, draft, state, **options)
        if host is not None:
            self._verified_ready.synchronize()
            return host[1], taps, taps_ready
        return verified.tolist(), taps, taps_ready

    def _commit_draft_taps(self, taps, accepted_slots, position, ready, continuing=False):
        path = _pack_slots(accepted_slots) if any(i != slot for i, slot in enumerate(accepted_slots)) else 0
        queue = getattr(self.drafter, "queue_verify_taps", None)
        if continuing and queue is not None and queue(taps, accepted_slots, position):
            return path
        accepted_taps = taps[list(accepted_slots)] if path else taps[:len(accepted_slots)]
        commit_after = getattr(self.drafter, "commit_after", None)
        if commit_after is None:
            self.drafter.commit_taps(accepted_taps, position)
        else:
            # Verification is complete. A tree gather must also precede the copy.
            commit_after(ready if not path else None, accepted_taps, position)
        return path

    @torch.inference_mode()
    def prefill(self, prompt_tokens, state) -> int:
        first, _ = self._prefill(prompt_tokens, state)
        return first

    @torch.inference_mode()
    def generate(self, prompt_tokens, state, *, gen_len=128, check_logits=None, after_prefill=None,
                 warmup_windows=False, on_token=None) -> dict:
        """Generate verified tokens. An on_token callback may return true to stop."""
        submission = getattr(self.target, "_host_submission", None)
        with nullcontext() if submission is None else submission():
            return self._generate(
                prompt_tokens, state, gen_len, check_logits, after_prefill, warmup_windows, on_token,
            )

    def _generate(self, prompt_tokens, state, gen_len, check_logits, after_prefill, warmup_windows, on_token):
        if type(gen_len) is not int or gen_len < 1:
            raise ValueError("gen_len must be a positive integer.")
        final_length = state.length + len(prompt_tokens) + gen_len - 1
        if final_length > self.max_context:
            raise ValueError("Prompt and requested output exceed max_context.")
        lookahead = self._max_width - 1 if gen_len > 1 and not self.adaptive_window else 0
        if final_length + lookahead > self.target.context_capacity:
            raise ValueError("Target cache capacity must also cover speculative lookahead.")
        start = perf_counter_ns()
        anchor, first = self._prefill(prompt_tokens, state, require_logits=check_logits is not None)
        if check_logits is not None:
            check_logits(self.logits)
        tokens, stopped = _emit_verified_tokens([anchor], on_token)
        if after_prefill is not None:
            after_prefill()
        decode_start = perf_counter_ns() if after_prefill is not None else first
        policy = self.policy
        rounds = accepted_tokens = drafted_tokens = 0
        tree_rounds = noncontiguous_commits = 0
        windows = [0] * self._max_width
        last = decode_start
        position = state.length
        note_anchor = getattr(self.drafter, "note_token", None)
        defer_commit = (self.target_commit_stream is not None
                        and getattr(self.target, "_lazy_gdn_commit", True)
                        and os.environ.get("FLAGMEGA_DFLASH2_DEFER_COMMIT", "1") == "1")
        pending = None
        warmup_costs = []
        observation = None
        while not stopped and len(tokens) < gen_len:
            remaining = gen_len - len(tokens)
            width = self._max_width
            warming = False
            tree_options = {}
            tree_parents = None
            if policy is None:
                draft = self._draft_with_pending_commit(self.drafter.draft, anchor, position, pending, state, None)
            else:
                draft, confidences = self._draft_with_pending_commit(
                    self.drafter.draft_with_confidence, anchor, position, pending, state, observation,
                )
                limit = policy.limit_width(min(width, remaining), context_len=position)
                draft, tree_parents, depths, warming = self._select_verify_window(
                    draft, confidences, limit, warmup_windows, rounds, position,
                )
                width = len(draft) + 1
                if tree_parents is not None:
                    tree_options = {
                        "tree_parents_packed": _pack_slots([0, *tree_parents]),
                        "tree_depths_packed": _pack_slots([0, *depths]),
                    }
            verified, taps, taps_ready = self._verify_target(width, [anchor, *draft], state, tree_options)
            new_tokens, accepted_slots, accepted = self._accepted_draft(draft, tree_parents, verified, remaining)
            visible_at = perf_counter_ns()
            new_tokens, stopped = _emit_verified_tokens(new_tokens, on_token)
            continuing = not stopped and len(new_tokens) < remaining
            keep = len(new_tokens)
            path = self._commit_draft_taps(taps, accepted_slots[:keep], position, taps_ready, continuing)
            tree_rounds += tree_parents is not None
            noncontiguous_commits += bool(path)
            pending = (new_tokens, path) if defer_commit and continuing else None
            if pending is None:
                self.target.commit_verify(
                    keep, new_tokens, state, stream=self.target_commit_stream,
                    **({"accept_path_packed": path} if path else {}),
                )
            tokens.extend(new_tokens)
            position += len(new_tokens)
            anchor = new_tokens[-1]
            if continuing:
                self._stage_anchor(anchor)
            if note_anchor is None:
                self.drafter.note_prompt(new_tokens)
            elif not continuing:
                # Accepted proposals already occupy vocabulary rows. The next draft
                # admits its own anchor, so only the final anchor needs a separate call.
                note_anchor(anchor)
            if policy is not None:
                observation = None
                elapsed_ms = (visible_at - last) / 1_000_000
                if warming:
                    # The first launch prepares the width. Seed from the faster replay.
                    warmup_index = rounds % _WARMUP_LAUNCHES_PER_WIDTH
                    warmup_costs.append(elapsed_ms)
                    if warmup_index == _WARMUP_LAUNCHES_PER_WIDTH - 1:
                        policy.seed_cost(width, min(warmup_costs[-2:]))
                        warmup_costs.clear()
                else:
                    sample = ((confidences[:width - 1], accepted, elapsed_ms) if tree_parents is None
                              else ((), accepted, elapsed_ms, width))
                    if pending is None:
                        policy.observe(*sample)
                    else:
                        observation = sample
            last = visible_at
            accepted_tokens += min(accepted, len(new_tokens)) if stopped else accepted
            drafted_tokens += len(draft)
            windows[width - 1] += 1
            rounds += 1
        return {
            "token_ids": tokens,
            "ttft_ms": (first - start) / 1_000_000,
            "decode_ms": (max(last, decode_start) - decode_start) / 1_000_000,
            "accepted_tokens": accepted_tokens,
            "drafted_tokens": drafted_tokens,
            "rounds": rounds,
            "tree_rounds": tree_rounds,
            "noncontiguous_commits": noncontiguous_commits,
            "avg_T": 1.0 + drafted_tokens / rounds if rounds else 0.0,
            "verify_window_counts": windows,
            "tokens_per_round": (len(tokens) - 1) / rounds if rounds else 0.0,
            "acceptance_rate": accepted_tokens / drafted_tokens if drafted_tokens else 0.0,
        }


def _validate_dflash2_sampling(sampling) -> None:
    if sampling.temperature != 0:
        raise ValueError("This DFlash2 serving bundle requires temperature=0.")


def _load_dflash2_session(backend, descriptor, *, warmup: bool = True):
    from pathlib import Path

    from flagmega.errors import ArtifactError
    from flagmega.io.artifact_paths import resolve_artifact_path

    if not getattr(backend, "_host_staged", False):
        raise ArtifactError("Unsupported speculative decoding provider for this serving backend.")
    root = Path(backend.model.artifact).resolve()
    drafter_source = resolve_artifact_path(root, descriptor["artifact_dir"])
    vocab_path = (
        resolve_artifact_path(root, descriptor["vocab"])
        if "vocab" in descriptor
        else None
    )
    session = DFlash2SpeculativeSession.load(
        backend.model,
        drafter_source,
        draft_vocab_path=vocab_path,
        target_head_path=resolve_artifact_path(root, descriptor["target_head"]),
        max_context=backend.capacity,
    )
    if warmup:
        session.warmup(backend.state)
    return session


def register_dflash2_speculative_provider() -> None:
    from flagmega.serving.core.speculative_registry import SpeculativeProvider, register_speculative_provider

    register_speculative_provider(
        SpeculativeProvider(
            method=DFlash2SpeculativeSession.method,
            validate_sampling=_validate_dflash2_sampling,
            load_session=_load_dflash2_session,
        ),
    )
