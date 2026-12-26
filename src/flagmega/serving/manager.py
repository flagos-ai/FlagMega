# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Thread-safe model lifecycle and generation manager for Ollama-compatible serving."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from flagmega.errors import ArtifactError
from flagmega.serving.backend import ArtifactBackend
from flagmega.serving.chat import load_tokenizer
from flagmega.serving.engine import TextGenerationEngine
from flagmega.serving.hexagon_ggml import HEXAGON_GGML_BACKEND, HexagonGgmlServerSession
from flagmega.serving.models.manager_completion import ModelCompletion
from flagmega.serving.models.manager_lifecycle import ModelLifecycle
from flagmega.serving.models.manager_types import CompletionOutput as CompletionOutput
from flagmega.serving.models.manager_types import ContextLengthExceededError as ContextLengthExceededError
from flagmega.serving.models.manager_types import ModelNotFoundError as ModelNotFoundError
from flagmega.serving.models.manager_types import ServeConfig as ServeConfig
from flagmega.serving.models.manager_types import ServingRequestError as ServingRequestError
from flagmega.serving.models.manager_types import utc_now_iso as utc_now_iso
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

def _default_backend_loader(record: InstalledModel, config: ServeConfig) -> Any:
    from flagmega.serving.arm_ggml import ARM_GGML_BACKEND, ARM_GGML_HARDWARE, has_arm_ggml

    if (
        record.backend == ARM_GGML_BACKEND
        or (record.backend == "cpp" and not record.managed and has_arm_ggml(record.artifact_dir))
    ):
        from flagmega.serving.arm_ggml.session import ArmGgmlSession

        if config.hardware.hardware != ARM_GGML_HARDWARE or (config.device or config.hardware.device) != "cpu":
            raise ArtifactError(f"ARM ggml bundle requires {ARM_GGML_HARDWARE} with device cpu.")
        return ArmGgmlSession(record.artifact_dir, ctx_size=config.ctx_size)
    if record.backend == HEXAGON_GGML_BACKEND:
        return HexagonGgmlServerSession.load(
            record.artifact_dir,
            gguf_override=config.checkpoint_override,
            ctx_size=config.ctx_size,
            trust_verified=config.fast_load,
        )
    device = config.device or config.hardware.device or "cuda:0"
    use_graph = config.cuda_graph and str(device).startswith("cuda")
    options: dict[str, Any] = {
        "device": device,
        "cuda_graph": use_graph,
        "warmups": config.warmups,
        "speculative_decoding": config.speculative_decoding,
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

class ModelManager(ModelLifecycle, ModelCompletion):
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

__all__ = [
    "CompletionOutput",
    "ContextLengthExceededError",
    "LoadedModel",
    "ModelManager",
    "ModelNotFoundError",
    "ServeConfig",
    "ServingRequestError",
    "parse_keep_alive",
    "utc_now_iso",
]
