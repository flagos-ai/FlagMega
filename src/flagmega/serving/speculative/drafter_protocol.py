# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target- and model-agnostic drafter protocol for speculative decoding."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class DrafterRuntime(Protocol):
    """Contract shared by compiled artifact drafters and specialized fast-paths."""

    @property
    def hidden_size(self) -> int: ...

    @property
    def tap_layers(self) -> tuple[int, ...]: ...

    @property
    def tap_width(self) -> int: ...

    @property
    def window(self) -> int: ...

    @property
    def block_size(self) -> int: ...

    def reset(self) -> None: ...

    def note_prompt(self, tokens: Any) -> None: ...

    def note_token(self, token_id: int) -> None: ...

    def commit_taps(self, taps: Any, position: int) -> None: ...

    def commit_after(self, event: Any, taps: Any, position: int, *, stream: Any = None) -> None: ...

    def draft(
        self,
        anchor: int,
        position: int,
        *,
        on_queued: Callable[[], None] | None = None,
        defer_anchor: bool = False,
    ) -> list[int]: ...

    def draft_with_confidence(
        self,
        anchor: int,
        position: int,
        *,
        on_queued: Callable[[], None] | None = None,
        defer_anchor: bool = False,
    ) -> tuple[list[int], Sequence[float]]: ...
