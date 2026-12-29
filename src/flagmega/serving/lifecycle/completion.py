# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare prompts and execute generation under the model lock."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flagmega.serving.lifecycle.manager import LoadedModel

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from flagmega.serving.core.protocol import (
    StreamingOutputSplitter,
    normalize_chat_messages,
    normalize_tools,
)
from flagmega.serving.lifecycle.generation import (
    _fallback_format_messages,
    _parse_generation_options,
    _prompt_starts_in_thinking,
    _StopAwareStream,
)
from flagmega.serving.lifecycle.types import (
    CompletionOutput,
    ContextLengthExceededError,
    ServingRequestError,
    utc_now_iso,
)


class ModelCompletion:
    """Prepare prompts and execute generation under the model lock."""

    def _encode_prompt(self, tokenizer: Any, prompt: str, *, system: str | None = None, raw: bool = False) -> list[int]:
        if not raw and system and getattr(tokenizer, "chat_template", None):
            messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
            tokens, _ = self._encode_messages(tokenizer, messages)
            return tokens
        text = f"{system}\n\n{prompt}" if (system and not raw) else prompt
        encoded = tokenizer.encode(text, add_special_tokens=not raw)
        return [int(token) for token in encoded]

    def _encode_messages(
        self,
        tokenizer: Any,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        template_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[list[int], bool]:
        normalized_messages = normalize_chat_messages(messages)
        normalized_tools = normalize_tools(tools)
        apply_template = getattr(tokenizer, "apply_chat_template", None)
        if callable(apply_template) and getattr(tokenizer, "chat_template", None):
            kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
            if normalized_tools:
                kwargs["tools"] = normalized_tools
            if template_kwargs:
                kwargs.update(template_kwargs)
            try:
                prompt = apply_template(normalized_messages, **kwargs)
            except TypeError:
                prompt = apply_template(normalized_messages, tokenize=True, add_generation_prompt=True)
            if isinstance(prompt, Mapping) and "input_ids" in prompt:
                prompt = prompt["input_ids"]
            if prompt and isinstance(prompt[0], (list, tuple)):
                prompt = prompt[0]
            token_ids = [int(token) for token in prompt]
            return token_ids, _prompt_starts_in_thinking(tokenizer, token_ids)
        token_ids = [
            int(token)
            for token in tokenizer.encode(_fallback_format_messages(normalized_messages), add_special_tokens=True)
        ]
        return token_ids, False

    def count_chat_tokens(
        self,
        model_name: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        template_kwargs: Mapping[str, Any] | None = None,
        fallback_model: str | None = None,
    ) -> int:
        """Count the exact tokenized prompt length for a chat request."""
        loaded, _ = self.ensure_loaded(model_name, fallback_model=fallback_model)
        if getattr(loaded.backend, "is_text_bridge", False):
            return loaded.backend.count_chat_tokens(messages, tools=tools)
        tokens, _ = self._encode_messages(
            loaded.tokenizer,
            messages,
            tools=tools,
            template_kwargs=template_kwargs,
        )
        return len(tokens)

    def _run_tokens(
        self,
        loaded: LoadedModel,
        prompt_tokens: Sequence[int],
        *,
        options: Mapping[str, Any] | None,
        on_chunk: Callable[[str], None],
        load_ns: int,
        started: float,
        tokenization_ms: float,
        on_delta: Callable[[str, str], None] | None = None,
        parse_structured: bool = False,
        starts_in_thinking: bool = False,
        tool_id_prefix: str = "toolu_",
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> CompletionOutput:

        if not prompt_tokens:
            raise ServingRequestError("Prompt encoded to zero tokens.")
        if len(prompt_tokens) >= loaded.engine.capacity:
            raise ContextLengthExceededError(
                prompt_tokens=len(prompt_tokens),
                max_tokens=loaded.engine.capacity,
            )
        sampling, max_new, stops = _parse_generation_options(options, loaded.engine.capacity, len(prompt_tokens))
        set_sampling = getattr(loaded.backend, "set_sampling", None)
        if callable(set_sampling):
            set_sampling(sampling)

        splitter: StreamingOutputSplitter | None = None
        if parse_structured:
            def _dispatch_delta(kind: str, delta: str) -> None:
                if on_delta is not None:
                    on_delta(kind, delta)
                elif kind == "text":
                    on_chunk(delta)

            splitter = StreamingOutputSplitter(
                _dispatch_delta,
                starts_in_thinking=starts_in_thinking,
                id_prefix=tool_id_prefix,
                tools=tools,
            )
            stream = _StopAwareStream(loaded.tokenizer, splitter.feed, stops, skip_special_tokens=False)
        else:
            stream = _StopAwareStream(loaded.tokenizer, on_chunk, stops, skip_special_tokens=True)

        result = loaded.engine.generate(
            prompt_tokens,
            max_new_tokens=max_new,
            on_token=stream.put,
            stop_predicate=lambda: stream.stopped,
            started_at=started,
            tokenization_ms=tokenization_ms,
        )
        stream.finish()
        if splitter is not None:
            splitter.finish()
        reason = "stop" if stream.stopped else result.finish_reason
        context = (*result.prompt_tokens, *result.token_ids)
        if splitter is not None:
            parsed = splitter.parsed()
            return CompletionOutput(
                model=loaded.record.name,
                text=parsed.content,
                done_reason=reason,
                context=context,
                load_duration_ns=load_ns,
                result=result,
                thinking=parsed.thinking,
                tool_calls=parsed.tool_calls,
            )
        return CompletionOutput(
            model=loaded.record.name,
            text=stream.text,
            done_reason=reason,
            context=context,
            load_duration_ns=load_ns,
            result=result,
        )

    def generate(
        self,
        model_name: str,
        prompt: str,
        *,
        system: str | None = None,
        raw: bool = False,
        options: Mapping[str, Any] | None = None,
        keep_alive: Any = None,
        on_chunk: Callable[[str], None] = lambda text: None,
        allow_auto_pull: bool | None = None,
    ) -> CompletionOutput | dict[str, Any]:
        """Run Ollama-style text completion (empty prompt preloads or unloads per keep_alive)."""
        from flagmega.serving.lifecycle.manager import parse_keep_alive

        if prompt == "":
            ttl = parse_keep_alive(keep_alive, default=self.config.default_keep_alive)
            if ttl == 0.0:
                record = self.store.get_model(model_name)
                if record is not None:
                    self.unload(record.name)
                return {"model": model_name, "created_at": utc_now_iso(), "response": "", "done": True,
                        "done_reason": "unload"}
            loaded, load_ns = self.ensure_loaded(model_name, keep_alive=keep_alive, allow_auto_pull=allow_auto_pull)
            return {"model": loaded.record.name, "created_at": utc_now_iso(), "response": "", "done": True,
                    "done_reason": "load", "load_duration": load_ns}

        with self._infer_lock:
            loaded, load_ns = self.ensure_loaded(model_name, keep_alive=keep_alive, allow_auto_pull=allow_auto_pull)
            try:
                if getattr(loaded.backend, "is_text_bridge", False):
                    text, reason, result = loaded.backend.generate_text(
                        prompt,
                        system=system,
                        raw=raw,
                        options=options,
                        on_chunk=on_chunk,
                    )
                    output = CompletionOutput(
                        model=loaded.record.name,
                        text=text,
                        done_reason=reason,
                        context=(),
                        load_duration_ns=load_ns,
                        result=result,
                    )
                else:
                    started = time.perf_counter()
                    tokens = self._encode_prompt(loaded.tokenizer, prompt, system=system, raw=raw)
                    tokenization_ms = (time.perf_counter() - started) * 1000
                    output = self._run_tokens(
                        loaded,
                        tokens,
                        options=options,
                        on_chunk=on_chunk,
                        load_ns=load_ns,
                        started=started,
                        tokenization_ms=tokenization_ms,
                    )
            finally:
                self._apply_keep_alive_post(loaded, keep_alive)
            return output

    def _chat_via_text_bridge(
        self,
        loaded: LoadedModel,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None,
        options: Mapping[str, Any] | None,
        on_chunk: Callable[[str], None],
        on_delta: Callable[[str, str], None] | None,
        tool_id_prefix: str,
        load_ns: int,
    ) -> CompletionOutput:
        def _dispatch_delta(kind: str, delta: str) -> None:
            if on_delta is not None:
                on_delta(kind, delta)
            elif kind == "text":
                on_chunk(delta)

        splitter = StreamingOutputSplitter(
            _dispatch_delta,
            starts_in_thinking=False,
            id_prefix=tool_id_prefix,
            tools=tools,
        )
        bridge_thinking: list[str] = []
        saw_bridge_content = False

        def _bridge_chunk(chunk: str) -> None:
            nonlocal saw_bridge_content
            if chunk:
                saw_bridge_content = True
                splitter.feed(chunk)

        def _bridge_delta(kind: str, delta: str) -> None:
            if kind == "thinking":
                if delta:
                    bridge_thinking.append(delta)
                    _dispatch_delta("thinking", delta)
            else:
                _bridge_chunk(delta)

        raw_text, raw_thinking, reason, result = loaded.backend.chat_text(
            messages,
            tools=tools,
            options=options,
            on_chunk=_bridge_chunk,
            on_delta=_bridge_delta,
        )
        if not bridge_thinking and raw_thinking:
            _dispatch_delta("thinking", raw_thinking)
        if not saw_bridge_content and raw_text:
            splitter.feed(raw_text)
        splitter.finish()
        parsed = splitter.parsed()
        explicit_thinking = ("".join(bridge_thinking) or raw_thinking).strip()
        if explicit_thinking and parsed.thinking:
            combined_thinking = f"{explicit_thinking}\n{parsed.thinking}"
        else:
            combined_thinking = explicit_thinking or parsed.thinking
        return CompletionOutput(
            model=loaded.record.name,
            text=parsed.content,
            done_reason=reason,
            context=(),
            load_duration_ns=load_ns,
            result=result,
            thinking=combined_thinking,
            tool_calls=parsed.tool_calls,
        )

    def chat(
        self,
        model_name: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        template_kwargs: Mapping[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
        keep_alive: Any = None,
        on_chunk: Callable[[str], None] = lambda text: None,
        on_delta: Callable[[str, str], None] | None = None,
        allow_auto_pull: bool | None = None,
        fallback_model: str | None = None,
        tool_id_prefix: str = "toolu_",
    ) -> CompletionOutput | dict[str, Any]:
        """Run Ollama-style multi-turn chat completion."""
        from flagmega.serving.lifecycle.manager import parse_keep_alive

        if not messages:
            ttl = parse_keep_alive(keep_alive, default=self.config.default_keep_alive)
            if ttl == 0.0:
                record = self.store.get_model(model_name)
                if record is not None:
                    self.unload(record.name)
                return {
                    "model": model_name,
                    "created_at": utc_now_iso(),
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "unload",
                }
            loaded, load_ns = self.ensure_loaded(
                model_name,
                keep_alive=keep_alive,
                allow_auto_pull=allow_auto_pull,
                fallback_model=fallback_model,
            )
            return {
                "model": loaded.record.name,
                "created_at": utc_now_iso(),
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "load",
                "load_duration": load_ns,
            }

        with self._infer_lock:
            loaded, load_ns = self.ensure_loaded(
                model_name,
                keep_alive=keep_alive,
                allow_auto_pull=allow_auto_pull,
                fallback_model=fallback_model,
            )
            try:
                if getattr(loaded.backend, "is_text_bridge", False):
                    output = self._chat_via_text_bridge(
                        loaded,
                        messages,
                        tools=tools,
                        options=options,
                        on_chunk=on_chunk,
                        on_delta=on_delta,
                        tool_id_prefix=tool_id_prefix,
                        load_ns=load_ns,
                    )
                else:
                    started = time.perf_counter()
                    tokens, starts_in_thinking = self._encode_messages(
                        loaded.tokenizer,
                        messages,
                        tools=tools,
                        template_kwargs=template_kwargs,
                    )
                    tokenization_ms = (time.perf_counter() - started) * 1000
                    output = self._run_tokens(
                        loaded,
                        tokens,
                        options=options,
                        on_chunk=on_chunk,
                        on_delta=on_delta,
                        parse_structured=True,
                        starts_in_thinking=starts_in_thinking,
                        tool_id_prefix=tool_id_prefix,
                        tools=tools,
                        load_ns=load_ns,
                        started=started,
                        tokenization_ms=tokenization_ms,
                    )
            finally:
                self._apply_keep_alive_post(loaded, keep_alive)
            return output
