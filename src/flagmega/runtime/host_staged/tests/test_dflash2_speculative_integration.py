# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Test dflash2 speculative integration."""

import torch


class FakeTarget:
    has_dflash2_verify = True
    context_capacity = 8192

    def __init__(self, accepted, calls):
        self.accepted = accepted
        self.calls = calls
        self.ev_taps_ready = object()
        self.require_logits = None

    def create_outputs(self):
        return torch.empty(1, 32), torch.empty(1, dtype=torch.int32)

    def reset_state(self, state, *, preserve_graphs):
        assert preserve_graphs
        state.length = 0

    def prefill_into(self, logits, next_token, prompt, state, *, dflash_taps_out, require_logits):
        state.length += len(prompt)
        next_token.fill_(11)
        assert dflash_taps_out.shape == (min(len(prompt), 2048), 10240)
        dflash_taps_out.fill_(4)
        self.require_logits = require_logits
        if require_logits:
            logits.copy_(torch.arange(32))
        self.calls.append(("prefill", state.length))

    def read_next_token(self, token, state):
        return token.item()

    def verify_into(self, logits, tokens, taps, draft, state, *, on_taps):
        self.calls.append(("verify", draft, state.length))
        predictions = [*draft[1:self.accepted + 1], 42]
        tokens[:len(predictions)] = torch.tensor(predictions)
        taps.fill_(5)
        on_taps(self.ev_taps_ready, taps)
        return tokens, taps

    def commit_verify(self, n_keep, accepted, state, *, stream):
        self.commit_stream = stream
        self.calls.append(("commit", n_keep, list(accepted), state.length))
        state.length += n_keep

class FakeDrafter:
    def __init__(self, calls, event):
        self.calls = calls
        self.event = event

    def reset(self):
        self.calls.append(("reset",))

    def note_prompt(self, tokens):
        self.calls.append(("note", list(tokens)))

    def commit_taps(self, taps, position):
        assert taps[0, 0].item() == 4
        self.calls.append(("prompt_taps", len(taps), position))

    def draft(self, anchor, position, *, on_queued=None):
        self.calls.append(("draft", anchor, position))
        if on_queued is not None:
            on_queued()
        return list(range(12, 19))

    def commit_after(self, event, taps, position, *, stream=None):
        assert event is self.event and taps[0, 0].item() == 5
        self.commit_stream = stream
        self.calls.append(("verify_taps", position))
