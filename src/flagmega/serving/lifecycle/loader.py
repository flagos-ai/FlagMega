# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve, load, cache and unload installed models."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flagmega.serving.lifecycle.manager import LoadedModel

import time
from pathlib import Path
from typing import Any

from flagmega.serving.engine.text_engine import TextGenerationEngine
from flagmega.serving.lifecycle.types import ModelNotFoundError
from flagmega.serving.registry.hardware.resolve import resolve_hardware
from flagmega.serving.registry.hub.ref import ProgressCallback, parse_model_ref
from flagmega.serving.registry.store import InstalledModel


class ModelLifecycle:
    """Resolve, load, cache and unload installed models."""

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
                spec = getattr(loaded.backend, "speculative_session", None)
                if spec is not None:
                    info["flagmega.speculative_decoding"] = spec.method
                    info["flagmega.speculative_requests"] = loaded.engine.speculative_requests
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

    def _resolve_record(
        self,
        model_name: str,
        *,
        allow_auto_pull: bool | None = None,
        fallback_model: str | None = None,
    ) -> InstalledModel:
        record = self.store.get_model(model_name) if model_name else None
        if record is not None:
            return record
        if fallback_model:
            if fallback_model != "__any__":
                fallback_record = self.store.get_model(fallback_model)
                if fallback_record is not None:
                    return fallback_record
            with self._lock:
                if len(self._loaded) == 1:
                    return next(iter(self._loaded.values())).record
            installed = self.store.list_models()
            if len(installed) == 1:
                return installed[0]
        auto_pull = self.config.auto_pull if allow_auto_pull is None else allow_auto_pull
        if auto_pull and model_name:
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
        fallback_model: str | None = None,
    ) -> tuple[LoadedModel, int]:
        """Ensure model is resident in memory and return (LoadedModel, load_duration_ns_for_this_call)."""
        from flagmega.serving.lifecycle.manager import LoadedModel, parse_keep_alive

        self.reap_expired()
        record = self._resolve_record(
            model_name,
            allow_auto_pull=allow_auto_pull,
            fallback_model=fallback_model,
        )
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
            if getattr(backend, "is_text_bridge", False):
                tokenizer, eos = None, ()
                engine = backend.engine_view
            else:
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
        from flagmega.serving.lifecycle.manager import parse_keep_alive

        ttl = parse_keep_alive(keep_alive, default=self.config.default_keep_alive)
        if ttl == 0.0:
            self.unload(loaded.record.name)
        else:
            now = time.monotonic()
            loaded.last_used_at = now
            loaded.expires_at = None if ttl is None else now + ttl
