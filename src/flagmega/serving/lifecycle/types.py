# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Serving configuration, errors, and request and model records."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flagmega.errors import ArtifactError
from flagmega.serving.core.protocol import (
    ParsedToolCall,
)
from flagmega.serving.engine.text_engine import GenerationResult
from flagmega.serving.registry.hardware.resolve import HardwareProfile


class ModelNotFoundError(ArtifactError):
    """Raised when a requested model is not present in the local serving store."""

class ServingRequestError(ValueError):
    """Raised when a client sends an invalid serving API request."""

class ContextLengthExceededError(ServingRequestError):
    """Raised when a prompt exceeds the loaded model's context capacity."""

    def __init__(self, *, prompt_tokens: int, max_tokens: int) -> None:
        self.prompt_tokens = int(prompt_tokens)
        self.max_tokens = int(max_tokens)
        super().__init__(
            f"Prompt length {self.prompt_tokens} exceeds context capacity {self.max_tokens}; "
            "reset or reduce the request"
        )

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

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
    speculative_decoding: bool = True

@dataclass(frozen=True)
class CompletionOutput:
    """Completed text and Ollama-compatible timing/token metrics."""

    model: str
    text: str
    done_reason: str
    context: tuple[int, ...]
    load_duration_ns: int
    result: GenerationResult
    thinking: str = ""
    tool_calls: tuple[ParsedToolCall, ...] = ()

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
            "prefill_token_count": metrics.prefill_tokens,
            "cached_prompt_tokens": metrics.cached_tokens,
            "prompt_eval_duration": round(metrics.prefill_ms * 1_000_000),
            "eval_count": metrics.output_tokens,
            "eval_duration": round(eval_ms * 1_000_000),
            **({"speculative": metrics.speculative} if metrics.speculative is not None else {}),
        }
