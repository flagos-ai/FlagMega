# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared host-staged decode/prefill contract for multi-bucket and bundle runtimes."""

from __future__ import annotations

from collections.abc import Sequence

from flagmega.errors import RuntimeContractError


class HostStagedRuntimeBase:
    """Common host-staged logits/token/state interface shared across backends."""

    result_kind = "host_staged_logits_token_state"

    def create_outputs(self):
        return self._decode.create_outputs()

    def read_next_token(self, token, state):
        return self._decode.read_next_token(token, state)

    @staticmethod
    def _validate_host_prefill_tokens(
        tokens: Sequence[int],
        *,
        state_length: int,
        vocab_size: int,
        capacity: int,
    ) -> list[int]:
        token_list = list(tokens)
        if any(type(token) is not int or not 0 <= token < vocab_size for token in token_list):
            raise RuntimeContractError("Host prefill requires valid token IDs.")
        if state_length + len(token_list) > capacity:
            raise RuntimeContractError("Host prefill exceeds artifact cache capacity.")
        return token_list


__all__ = ["HostStagedRuntimeBase"]
