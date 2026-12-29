# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Normalize and execute generation and chat requests."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from flagmega.serving.core.chat import TextStream
from flagmega.serving.core.sampling import SamplingConfig
from flagmega.serving.lifecycle.types import ServingRequestError


class _StopAwareStream:
    """Wrap TextStream with stop-sequence holdback so stop tokens are never leaked."""

    def __init__(
        self,
        tokenizer: Any,
        emit: Callable[[str], None],
        stops: Sequence[str],
        *,
        skip_special_tokens: bool = True,
    ) -> None:
        self._stops = tuple(item for item in stops if item)
        self._holdback = max((len(item) for item in self._stops), default=0) - 1
        self._emit = emit
        self._stream = TextStream(tokenizer, self._on_chunk, skip_special_tokens=skip_special_tokens)
        self._buffer = ""
        self._emitted_parts: list[str] = []
        self.stopped = False

    def _on_chunk(self, chunk: str) -> None:
        if self.stopped:
            return
        self._buffer += chunk
        if self._stops:
            earliest = -1
            for stop in self._stops:
                idx = self._buffer.find(stop)
                if idx != -1 and (earliest == -1 or idx < earliest):
                    earliest = idx
            if earliest != -1:
                prefix = self._buffer[:earliest]
                if prefix:
                    self._emitted_parts.append(prefix)
                    self._emit(prefix)
                self._buffer = ""
                self.stopped = True
                return
            if self._holdback > 0 and len(self._buffer) > self._holdback:
                flushable = self._buffer[: -self._holdback]
                self._buffer = self._buffer[-self._holdback:]
                self._emitted_parts.append(flushable)
                self._emit(flushable)
                return
            if self._holdback > 0:
                return
        self._emitted_parts.append(self._buffer)
        self._emit(self._buffer)
        self._buffer = ""

    def put(self, token: int) -> None:
        if not self.stopped:
            self._stream.put(token)

    def finish(self) -> None:
        if not self.stopped:
            self._stream.finish()
        if not self.stopped and self._buffer:
            self._emitted_parts.append(self._buffer)
            self._emit(self._buffer)
            self._buffer = ""

    @property
    def text(self) -> str:
        return "".join(self._emitted_parts)

def _parse_generation_options(options: Mapping[str, Any] | None, capacity: int, prompt_len: int) -> tuple[
    SamplingConfig, int, tuple[str, ...]
]:
    opts = options or {}
    if not isinstance(opts, Mapping):
        raise ServingRequestError("options must be a JSON object.")
    temp = float(opts.get("temperature", 0.0))
    top_k = int(opts.get("top_k", 0))
    top_p = float(opts.get("top_p", 1.0))
    seed = int(opts.get("seed", 0))
    try:
        sampling = SamplingConfig(temperature=temp, top_k=top_k, top_p=top_p, seed=seed)
    except ValueError as error:
        raise ServingRequestError(str(error)) from error

    remaining = max(1, capacity - prompt_len)
    raw_predict = opts.get("num_predict", 128)
    if not isinstance(raw_predict, int) or isinstance(raw_predict, bool):
        raise ServingRequestError("options.num_predict must be an integer.")
    max_new = remaining if raw_predict <= 0 else min(raw_predict, remaining)

    raw_stop = opts.get("stop")
    if raw_stop is None:
        stops: tuple[str, ...] = ()
    elif isinstance(raw_stop, str):
        stops = (raw_stop,)
    elif isinstance(raw_stop, Sequence) and all(isinstance(item, str) for item in raw_stop):
        stops = tuple(raw_stop)
    else:
        raise ServingRequestError("options.stop must be a string or list of strings.")
    return sampling, max_new, stops

def _fallback_format_messages(messages: Sequence[Mapping[str, Any]]) -> str:
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role") or "user")
        content = str(message.get("content") or "")
        parts.append(f"{role}: {content}\n")
    parts.append("assistant: ")
    return "".join(parts)

def _prompt_starts_in_thinking(tokenizer: Any, token_ids: Sequence[int]) -> bool:
    if not token_ids:
        return False
    tail_ids = list(token_ids[-8:])
    try:
        tail = tokenizer.decode(tail_ids, skip_special_tokens=False)
    except TypeError:
        try:
            tail = tokenizer.decode(tail_ids)
        except Exception:
            return False
    except Exception:
        return False
    if not isinstance(tail, str):
        return False
    after = tail.split("<|im_start|>assistant")[-1] if "<|im_start|>assistant" in tail else tail
    return after.rfind("<think>") > after.rfind("</think>")
