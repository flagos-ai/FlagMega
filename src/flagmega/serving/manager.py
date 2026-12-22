# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Thread-safe model lifecycle and generation manager for Ollama-compatible serving."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from flagmega.errors import ArtifactError
from flagmega.serving.backend import ArtifactBackend
from flagmega.serving.chat import TextStream, load_tokenizer
from flagmega.serving.engine import GenerationResult, TextGenerationEngine
from flagmega.serving.hardware import HardwareProfile, resolve_hardware
from flagmega.serving.hub import ProgressCallback, parse_model_ref
from flagmega.serving.sampling import SamplingConfig
from flagmega.serving.store import InstalledModel, ModelStore

_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ns|us|µs|ms|s|m|h)")
_DURATION_UNITS = {
    "ns": 1e-9,
    "us": 1e-6,
    "µs": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
}


class ModelNotFoundError(ArtifactError):
    """Raised when a requested model is not present in the local serving store."""


class ServingRequestError(ValueError):
    """Raised when a client sends an invalid serving API request."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_keep_alive(value: Any, *, default: float | None = 300.0) -> float | None:
    """Parse an Ollama keep_alive duration into seconds (0.0=unload, None=forever)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return 0.0 if not value else default
    if isinstance(value, (int, float)):
        if value < 0:
            return None
        return float(value)
    if isinstance(value, str):
        text = value.strip().casefold()
        if not text:
            return default
        if text in {"never", "inf", "infinite"}:
            return None
        if text.startswith("-"):
            return None
        try:
            numeric = float(text)
        except ValueError:
            pass
        else:
            return None if numeric < 0 else numeric
        pos = 0
        total = 0.0
        for match in _DURATION_PART.finditer(text):
            if match.start() != pos:
                raise ServingRequestError(f"Invalid keep_alive duration {value!r}.")
            total += float(match.group(1)) * _DURATION_UNITS[match.group(2)]
            pos = match.end()
        if pos != len(text) or pos == 0:
            raise ServingRequestError(f"Invalid keep_alive duration {value!r}.")
        return total
    raise ServingRequestError(f"Invalid keep_alive value {value!r}.")


class _StopAwareStream:
    """Wrap TextStream with stop-sequence holdback so stop tokens are never leaked."""

    def __init__(self, tokenizer: Any, emit: Callable[[str], None], stops: Sequence[str]) -> None:
        self._stops = tuple(item for item in stops if item)
        self._holdback = max((len(item) for item in self._stops), default=0) - 1
        self._emit = emit
        self._stream = TextStream(tokenizer, self._on_chunk)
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


@dataclass
class LoadedModel:
    """In-memory runtime, engine, and tokenizer bound to an installed model."""

    record: InstalledModel
    backend: Any
    engine: TextGenerationEngine
    tokenizer: Any
    eos_token_ids: tuple[int, ...]
    loaded_at: float
    last_used_at: float
    expires_at: float | None
    load_duration_ns: int
    size_vram: int

    def expires_at_iso(self) -> str:
        if self.expires_at is None:
            return "0001-01-01T00:00:00Z"
        delta = max(0.0, self.expires_at - time.monotonic())
        dt = datetime.now(timezone.utc) + timedelta(seconds=delta)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    def to_ollama_ps(self) -> dict[str, Any]:
        tag = self.record.to_ollama_tag()
        return {
            **tag,
            "expires_at": self.expires_at_iso(),
            "size_vram": self.size_vram,
            "context_length": self.engine.capacity,
        }


@dataclass(frozen=True)
class ServeConfig:
    """Runtime defaults for ModelManager."""

    hardware: HardwareProfile
    device: str | None = None
    ctx_size: int | None = None
    cuda_graph: bool = True
    fast_load: bool = False
    warmups: int = 3
    default_keep_alive: float | None = 300.0
    max_loaded_models: int = 1
    auto_pull: bool = False
    default_hub: str = "auto"
    hub_token: str | None = None
    checkpoint_override: Path | None = None


@dataclass(frozen=True)
class CompletionOutput:
    """Completed text and Ollama-compatible timing/token metrics."""

    model: str
    text: str
    done_reason: str
    context: tuple[int, ...]
    load_duration_ns: int
    result: GenerationResult

    def ollama_metrics(self) -> dict[str, Any]:
        metrics = self.result.metrics
        decode_ms = sum(metrics.decode_step_ms)
        eval_ms = decode_ms if decode_ms > 0 else max(0.0, metrics.total_ms - metrics.prefill_ms)
        return {
            "done": True,
            "done_reason": "stop" if self.done_reason in {"eos", "stop"} else self.done_reason,
            "total_duration": round(metrics.total_ms * 1_000_000),
            "load_duration": self.load_duration_ns,
            "prompt_eval_count": metrics.prompt_tokens,
            "prompt_eval_duration": round(metrics.prefill_ms * 1_000_000),
            "eval_count": metrics.output_tokens,
            "eval_duration": round(eval_ms * 1_000_000),
        }


def _default_backend_loader(record: InstalledModel, config: ServeConfig) -> Any:
    device = config.device or config.hardware.device or "cuda:0"
    use_graph = config.cuda_graph and str(device).startswith("cuda")
    options: dict[str, Any] = {
        "device": device,
        "cuda_graph": use_graph,
        "warmups": config.warmups,
    }
    if config.fast_load:
        options["trust_verified"] = True
    return ArtifactBackend.load(record.artifact_dir, **options)


def _default_tokenizer_loader(record: InstalledModel, backend: Any, config: ServeConfig) -> tuple[Any, tuple[int, ...]]:
    tok_dir = record.tokenizer_dir or config.checkpoint_override
    if tok_dir is None:
        raise ArtifactError(
            f"Model {record.name!r} has no bundled tokenizer files. "
            "Pass --checkpoint PATH when starting `flagmega serve` or bundle tokenizer files in the artifact repo."
        )
    return load_tokenizer(tok_dir, backend, require_config=False)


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


class ModelManager:
    """Coordinate model pulling, caching, keep-alive eviction, and synchronized inference."""

    def __init__(
        self,
        store: ModelStore,
        config: ServeConfig,
        *,
        backend_loader: Callable[[InstalledModel, ServeConfig], Any] | None = None,
        tokenizer_loader: Callable[[InstalledModel, Any, ServeConfig], tuple[Any, tuple[int, ...]]] | None = None,
        hub_client: Any = None,
    ) -> None:
        self.store = store
        self.config = config
        self._backend_loader = backend_loader or _default_backend_loader
        self._tokenizer_loader = tokenizer_loader or _default_tokenizer_loader
        self._hub_client = hub_client
        self._lock = threading.RLock()
        self._infer_lock = threading.Lock()
        self._loaded: dict[str, LoadedModel] = {}

    def list_tags(self) -> list[dict[str, Any]]:
        return [model.to_ollama_tag() for model in self.store.list_models()]

    def list_running(self) -> list[dict[str, Any]]:
        self.reap_expired()
        with self._lock:
            return [loaded.to_ollama_ps() for loaded in self._loaded.values()]

    def show_model(self, name: str) -> dict[str, Any]:
        record = self.store.get_model(name)
        if record is None:
            raise ModelNotFoundError(f"model {name!r} not found")
        info: dict[str, Any] = {
            "flagmega.target": record.target,
            "flagmega.hardware": record.hardware,
            "flagmega.variant": record.variant,
            "flagmega.backend": record.backend,
            "flagmega.source": record.source,
            "flagmega.hub": record.hub,
            "flagmega.artifact_dir": str(record.artifact_dir),
        }
        with self._lock:
            loaded = self._loaded.get(record.name)
            if loaded is not None:
                info["flagmega.context_length"] = loaded.engine.capacity
                info["flagmega.vocab_size"] = loaded.backend.vocab_size
                info["flagmega.num_layers"] = getattr(loaded.backend, "num_layers", None)
        return {
            "modelfile": f"FROM {record.source or record.artifact_dir}\n",
            "parameters": "",
            "template": "",
            "details": record.to_ollama_tag()["details"],
            "model_info": info,
            "modified_at": record.modified_at,
        }

    def pull(
        self,
        model_ref: str,
        *,
        name: str | None = None,
        hardware: str | None = None,
        hub: str | None = None,
        revision: str | None = None,
        token: str | None = None,
        checkpoint: str | Path | None = None,
        progress: ProgressCallback | None = None,
    ) -> InstalledModel:
        profile = (
            resolve_hardware(hardware=hardware, device=self.config.device)
            if hardware
            else self.config.hardware
        )
        record = self.store.pull_model(
            model_ref,
            profile,
            name=name,
            hub=hub or self.config.default_hub,
            revision=revision,
            token=token or self.config.hub_token,
            checkpoint=checkpoint or self.config.checkpoint_override,
            client=self._hub_client,
            progress=progress,
        )
        # If this model name was previously loaded with an older artifact, unload it.
        self.unload(record.name)
        return record

    def delete(self, name: str) -> InstalledModel:
        record = self.store.get_model(name)
        if record is None:
            raise ModelNotFoundError(f"model {name!r} not found")
        self.unload(record.name)
        return self.store.delete_model(record.name)

    def unload(self, name: str) -> bool:
        with self._lock:
            loaded = self._loaded.pop(name, None)
        if loaded is None:
            return False
        loaded.backend.close()
        return True

    def reap_expired(self) -> int:
        now = time.monotonic()
        expired: list[LoadedModel] = []
        with self._lock:
            for key in [k for k, v in self._loaded.items() if v.expires_at is not None and v.expires_at <= now]:
                expired.append(self._loaded.pop(key))
        for item in expired:
            item.backend.close()
        return len(expired)

    def close(self) -> None:
        with self._lock:
            items = list(self._loaded.values())
            self._loaded.clear()
        for item in items:
            item.backend.close()

    def _resolve_record(self, model_name: str, *, allow_auto_pull: bool | None = None) -> InstalledModel:
        record = self.store.get_model(model_name)
        if record is not None:
            return record
        auto_pull = self.config.auto_pull if allow_auto_pull is None else allow_auto_pull
        if auto_pull:
            parsed = parse_model_ref(model_name, hub=self.config.default_hub)
            if parsed.kind in {"huggingface", "modelscope", "local"}:
                return self.pull(model_name)
        raise ModelNotFoundError(f"model {model_name!r} not found, try pulling it first")

    def ensure_loaded(
        self,
        model_name: str,
        *,
        keep_alive: Any = None,
        allow_auto_pull: bool | None = None,
    ) -> tuple[LoadedModel, int]:
        """Ensure model is resident in memory and return (LoadedModel, load_duration_ns_for_this_call)."""
        self.reap_expired()
        record = self._resolve_record(model_name, allow_auto_pull=allow_auto_pull)
        ttl = parse_keep_alive(keep_alive, default=self.config.default_keep_alive)
        now = time.monotonic()
        with self._lock:
            existing = self._loaded.get(record.name)
            if existing is not None:
                existing.last_used_at = now
                existing.expires_at = None if ttl is None else now + ttl
                return existing, 0
            while len(self._loaded) >= max(1, self.config.max_loaded_models):
                victim_key = min(self._loaded, key=lambda key: self._loaded[key].last_used_at)
                victim = self._loaded.pop(victim_key)
                victim.backend.close()

        started = time.perf_counter()
        backend = self._backend_loader(record, self.config)
        try:
            tokenizer, eos = self._tokenizer_loader(record, backend, self.config)
            engine = TextGenerationEngine(backend, eos_token_ids=eos, context_size=self.config.ctx_size)
        except BaseException:
            backend.close()
            raise
        load_ns = round((time.perf_counter() - started) * 1_000_000_000)
        vram = record.size
        info_fn = getattr(backend, "info", None)
        if callable(info_fn):
            try:
                allocated = info_fn().get("allocated_bytes")
                if isinstance(allocated, int) and allocated > 0:
                    vram = allocated
            except Exception:
                pass
        now = time.monotonic()
        loaded = LoadedModel(
            record=record,
            backend=backend,
            engine=engine,
            tokenizer=tokenizer,
            eos_token_ids=tuple(eos),
            loaded_at=now,
            last_used_at=now,
            expires_at=None if ttl is None else now + ttl,
            load_duration_ns=load_ns,
            size_vram=vram,
        )
        with self._lock:
            self._loaded[record.name] = loaded
        return loaded, load_ns

    def _apply_keep_alive_post(self, loaded: LoadedModel, keep_alive: Any) -> None:
        ttl = parse_keep_alive(keep_alive, default=self.config.default_keep_alive)
        if ttl == 0.0:
            self.unload(loaded.record.name)
        else:
            now = time.monotonic()
            loaded.last_used_at = now
            loaded.expires_at = None if ttl is None else now + ttl

    def _encode_prompt(self, tokenizer: Any, prompt: str, *, system: str | None = None, raw: bool = False) -> list[int]:
        if not raw and system and getattr(tokenizer, "chat_template", None):
            messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
            return self._encode_messages(tokenizer, messages)
        text = f"{system}\n\n{prompt}" if (system and not raw) else prompt
        encoded = tokenizer.encode(text, add_special_tokens=not raw)
        return [int(token) for token in encoded]

    def _encode_messages(self, tokenizer: Any, messages: Sequence[Mapping[str, Any]]) -> list[int]:
        apply_template = getattr(tokenizer, "apply_chat_template", None)
        if callable(apply_template) and getattr(tokenizer, "chat_template", None):
            prompt = apply_template(list(messages), tokenize=True, add_generation_prompt=True)
            if isinstance(prompt, Mapping) and "input_ids" in prompt:
                prompt = prompt["input_ids"]
            if prompt and isinstance(prompt[0], (list, tuple)):
                prompt = prompt[0]
            return [int(token) for token in prompt]
        return [int(token) for token in tokenizer.encode(_fallback_format_messages(messages), add_special_tokens=True)]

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
    ) -> CompletionOutput:
        if not prompt_tokens:
            raise ServingRequestError("Prompt encoded to zero tokens.")
        sampling, max_new, stops = _parse_generation_options(options, loaded.engine.capacity, len(prompt_tokens))
        set_sampling = getattr(loaded.backend, "set_sampling", None)
        if callable(set_sampling):
            set_sampling(sampling)
        stream = _StopAwareStream(loaded.tokenizer, on_chunk, stops)
        result = loaded.engine.generate(
            prompt_tokens,
            max_new_tokens=max_new,
            on_token=stream.put,
            stop_predicate=lambda: stream.stopped,
            started_at=started,
            tokenization_ms=tokenization_ms,
        )
        stream.finish()
        reason = "stop" if stream.stopped else result.finish_reason
        context = (*result.prompt_tokens, *result.token_ids)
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

    def chat(
        self,
        model_name: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        options: Mapping[str, Any] | None = None,
        keep_alive: Any = None,
        on_chunk: Callable[[str], None] = lambda text: None,
        allow_auto_pull: bool | None = None,
    ) -> CompletionOutput | dict[str, Any]:
        """Run Ollama-style multi-turn chat completion."""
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
            loaded, load_ns = self.ensure_loaded(model_name, keep_alive=keep_alive, allow_auto_pull=allow_auto_pull)
            return {
                "model": loaded.record.name,
                "created_at": utc_now_iso(),
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "load",
                "load_duration": load_ns,
            }

        with self._infer_lock:
            loaded, load_ns = self.ensure_loaded(model_name, keep_alive=keep_alive, allow_auto_pull=allow_auto_pull)
            try:
                started = time.perf_counter()
                tokens = self._encode_messages(loaded.tokenizer, messages)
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


__all__ = [
    "CompletionOutput",
    "LoadedModel",
    "ModelManager",
    "ModelNotFoundError",
    "ServeConfig",
    "ServingRequestError",
    "parse_keep_alive",
    "utc_now_iso",
]
