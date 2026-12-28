# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model hub resolution and branch-per-variant (Option B) FlagMega artifact downloading."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flagmega.errors import ArtifactError
from flagmega.serving.registry.hub.clients import HuggingFaceHubClient as HuggingFaceHubClient
from flagmega.serving.registry.hub.clients import ModelScopeHubClient as ModelScopeHubClient
from flagmega.serving.registry.hub.clients import _BaseHubClient
from flagmega.serving.registry.hub.download import download_hub_artifact as download_hub_artifact
from flagmega.serving.registry.hub.download import verify_artifact_directory as verify_artifact_directory
from flagmega.serving.registry.hub.http import _TOKENIZER_FILENAMES as _TOKENIZER_FILENAMES
from flagmega.serving.registry.hub.http import HUB_INDEX_FILENAME as HUB_INDEX_FILENAME
from flagmega.serving.registry.hub.http import HUB_INDEX_SCHEMA as HUB_INDEX_SCHEMA
from flagmega.serving.registry.hub.http import ProgressCallback as ProgressCallback
from flagmega.serving.registry.hub.http import _SafeRedirectHandler

_HTTP_OPENER = urllib.request.build_opener(_SafeRedirectHandler)

@dataclass(frozen=True)
class ParsedModelRef:
    """Normalized model reference parsed from CLI arguments or Ollama API payloads."""

    raw: str
    kind: str  # "local", "huggingface", "modelscope", "installed"
    repo_id: str | None = None
    endpoint: str | None = None
    revision: str | None = None
    explicit_revision: bool = False
    variant: str | None = None
    local_path: str | None = None
    canonical_name: str = ""

@dataclass(frozen=True)
class ArtifactVariant:
    """One branch-backed hardware/dtype FlagMega artifact variant from flagmega-hub.json."""

    id: str
    revision: str
    hardware: tuple[str, ...]
    target: str | None = None
    tokenizer_path: str | None = None
    tokenizer_repo: str | None = None
    quantization: str | None = None
    backend: str | None = None
    min_vram_gb: float | None = None
    flagmega_version: str | None = None
    metadata: Mapping[str, Any] = ()

    def to_mapping(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "revision": self.revision,
            "hardware": list(self.hardware),
            "target": self.target,
            "tokenizer_path": self.tokenizer_path,
            "tokenizer_repo": self.tokenizer_repo,
            "quantization": self.quantization,
            "backend": self.backend,
            "min_vram_gb": self.min_vram_gb,
            "flagmega_version": self.flagmega_version,
            "metadata": dict(self.metadata) if isinstance(self.metadata, Mapping) else {},
        }

@dataclass(frozen=True)
class DownloadedArtifact:
    """Result of downloading and verifying a FlagMega artifact into a target directory."""

    artifact_dir: Path
    tokenizer_dir: Path | None
    variant: ArtifactVariant
    source_ref: ParsedModelRef
    manifest: Mapping[str, Any]

def _default_hub() -> str:
    env_hub = os.environ.get("FLAGMEGA_HUB", "huggingface").strip().casefold()
    return _normalize_hub_name(env_hub or "huggingface")

def _normalize_hub_name(hub: str) -> str:
    lowered = hub.strip().casefold()
    if lowered in {"auto", ""}:
        return "auto"
    if lowered in {"hf", "huggingface", "hugging-face"}:
        return "huggingface"
    if lowered in {"ms", "modelscope", "model-scope"}:
        return "modelscope"
    if lowered == "local":
        return "local"
    raise ArtifactError(f"Unsupported hub {hub!r}. Expected one of: auto, huggingface, modelscope, local.")

def _split_repo_tag_rev(spec: str) -> tuple[str, str | None, str | None]:
    revision = None
    variant = None
    body = spec.strip()
    if "@" in body:
        body, revision = body.rsplit("@", 1)
    if ":" in body:
        body, variant = body.rsplit(":", 1)
    clean_variant = (variant.strip() or None) if variant else None
    clean_rev = (revision.strip() or None) if revision else None
    return body.strip("/"), clean_variant, clean_rev

def _parse_repo_tail(tail: Sequence[str]) -> str | None:
    if len(tail) >= 2 and tail[0] in {"tree", "blob", "resolve"}:
        return tail[1]
    return None

def _parse_http_url(ref: str, *, hub: str, revision: str | None) -> ParsedModelRef:
    parsed = urllib.parse.urlsplit(ref)
    host = (parsed.hostname or "").casefold()
    origin = f"{parsed.scheme}://{parsed.netloc}"
    parts = [part for part in parsed.path.split("/") if part]

    is_ms = hub == "modelscope" or host in {
        "modelscope.cn", "www.modelscope.cn", "modelscope.com", "www.modelscope.com",
    }
    is_hf = hub == "huggingface" or host in {"huggingface.co", "www.huggingface.co", "hf-mirror.com", "hf.co"}
    if not is_ms and not is_hf:
        # Allow custom Hugging Face-compatible mirror domains with /owner/repo paths.
        is_hf = len(parts) >= 2

    kind = "modelscope" if is_ms else "huggingface"
    offset = 1 if parts and parts[0] == "models" else 0
    if len(parts) - offset < 2:
        raise ArtifactError(
            f"Expected a Hugging Face or ModelScope repository URL (<origin>/<owner>/<repo>), got {ref!r}."
        )
    repo_id = f"{parts[offset]}/{parts[offset + 1]}"
    url_rev = _parse_repo_tail(parts[offset + 2:])
    default_rev = "master" if kind == "modelscope" else "main"
    explicit = revision is not None or url_rev is not None
    return ParsedModelRef(
        raw=ref,
        kind=kind,
        repo_id=repo_id,
        endpoint=origin,
        revision=revision or url_rev or default_rev,
        explicit_revision=explicit,
        canonical_name=repo_id,
    )

def parse_model_ref(ref: str, *, hub: str = "auto", revision: str | None = None) -> ParsedModelRef:
    """Classify a model reference into local path, Hugging Face, ModelScope, or installed name."""
    raw = ref.strip()
    if not raw:
        raise ArtifactError("Model reference must be non-empty.")
    hub_kind = _normalize_hub_name(hub)

    if raw.startswith(("http://", "https://")):
        return _parse_http_url(raw, hub=hub_kind, revision=revision)

    for scheme, kind in (("hf://", "huggingface"), ("ms://", "modelscope"), ("modelscope://", "modelscope")):
        if raw.startswith(scheme):
            body, variant, parsed_rev = _split_repo_tag_rev(raw[len(scheme):])
            parts = [part for part in body.split("/") if part]
            if len(parts) != 2:
                raise ArtifactError(f"Expected {scheme}<owner>/<repo>[:variant][@revision], got {raw!r}.")
            repo_id = f"{parts[0]}/{parts[1]}"
            default_rev = "master" if kind == "modelscope" else "main"
            return ParsedModelRef(
                raw=raw,
                kind=kind,
                repo_id=repo_id,
                revision=revision or parsed_rev or default_rev,
                explicit_revision=(revision is not None or parsed_rev is not None),
                variant=variant,
                canonical_name=f"{repo_id}:{variant}" if variant else repo_id,
            )

    expanded = Path(raw).expanduser()
    if hub_kind == "local" or raw.startswith(("/", "./", "../", "~")) or expanded.exists():
        resolved = expanded.resolve()
        return ParsedModelRef(
            raw=raw,
            kind="local",
            local_path=str(resolved),
            canonical_name=resolved.name,
        )

    body, variant, parsed_rev = _split_repo_tag_rev(raw)
    if "/" in body:
        parts = [part for part in body.split("/") if part]
        if len(parts) != 2:
            raise ArtifactError(f"Expected <owner>/<repo>[:variant][@revision], got {raw!r}.")
        resolved_hub = _default_hub() if hub_kind == "auto" else hub_kind
        if resolved_hub not in {"huggingface", "modelscope"}:
            resolved_hub = "huggingface"
        repo_id = f"{parts[0]}/{parts[1]}"
        default_rev = "master" if resolved_hub == "modelscope" else "main"
        return ParsedModelRef(
            raw=raw,
            kind=resolved_hub,
            repo_id=repo_id,
            revision=revision or parsed_rev or default_rev,
            explicit_revision=(revision is not None or parsed_rev is not None),
            variant=variant,
            canonical_name=f"{repo_id}:{variant}" if variant else repo_id,
        )

    return ParsedModelRef(
        raw=raw,
        kind="installed",
        variant=variant,
        canonical_name=raw,
    )

def _client_for_ref(ref: ParsedModelRef, *, token: str | None = None) -> _BaseHubClient:

    if ref.kind == "huggingface":
        return HuggingFaceHubClient(endpoint=ref.endpoint, token=token)
    if ref.kind == "modelscope":
        return ModelScopeHubClient(endpoint=ref.endpoint, token=token)
    raise ArtifactError(f"Model reference {ref.raw!r} is not a Hub repository.")

def _parse_variant_entry(
    raw: Mapping[str, Any],
    *,
    index: int,
    default_tok_path: str | None,
    default_tok_repo: str | None,
) -> ArtifactVariant:
    variant_id = str(raw.get("id") or raw.get("name") or f"variant-{index}").strip()
    for forbidden in ("path", "archive", "url"):
        val = raw.get(forbidden)
        if val not in (None, ""):
            raise ArtifactError(
                f"Variant {variant_id!r} sets unsupported field {forbidden!r}. "
                "FlagMega Hub repositories use branch-per-variant layout: each variant must set "
                "'revision' pointing to a branch whose root contains artifact.json."
            )
    revision = str(raw.get("revision") or "").strip()
    if not revision:
        raise ArtifactError(
            f"Variant {variant_id!r} is missing required 'revision' (branch name containing artifact.json at root)."
        )
    hardware_field = raw.get("hardware", ())
    if isinstance(hardware_field, str):
        hardware_tuple = (hardware_field.strip(),) if hardware_field.strip() else ()
    elif isinstance(hardware_field, Sequence):
        hardware_tuple = tuple(item.strip() for item in hardware_field if isinstance(item, str) and item.strip())
    else:
        hardware_tuple = ()
    if not hardware_tuple:
        raise ArtifactError(f"Variant {variant_id!r} must declare at least one exact card model in 'hardware'.")
    tok_path = raw.get("tokenizer_path", default_tok_path)
    tok_repo = raw.get("tokenizer_repo") or default_tok_repo
    return ArtifactVariant(
        id=variant_id,
        revision=revision,
        hardware=hardware_tuple,
        target=str(raw["target"]) if raw.get("target") else None,
        tokenizer_path=str(tok_path).strip("/") if isinstance(tok_path, str) and tok_path.strip("/") else None,
        tokenizer_repo=str(tok_repo) if isinstance(tok_repo, str) and tok_repo.strip() else None,
        quantization=str(raw["quantization"]) if raw.get("quantization") else None,
        backend=str(raw["backend"]) if raw.get("backend") else None,
        min_vram_gb=float(raw["min_vram_gb"]) if raw.get("min_vram_gb") is not None else None,
        flagmega_version=str(raw["flagmega_version"]) if raw.get("flagmega_version") else None,
        metadata={
            k: v for k, v in raw.items()
            if k not in {"id", "revision", "hardware", "target", "tokenizer_path", "tokenizer_repo"}
        },
    )

def parse_hub_index(data: Mapping[str, Any]) -> tuple[list[ArtifactVariant], dict[str, Any]]:
    """Parse a strict branch-per-variant flagmega.hub-index/v1 JSON document."""
    if not isinstance(data, Mapping) or data.get("schema") != HUB_INDEX_SCHEMA or not isinstance(
        data.get("variants"), list
    ):
        raise ArtifactError(f"Expected {HUB_INDEX_SCHEMA} with a variants list.")

    default_tok_path = data.get("default_tokenizer_path") or data.get("tokenizer_path")
    default_tok_repo = data.get("tokenizer_repo")
    variants = [
        _parse_variant_entry(
            raw,
            index=index,
            default_tok_path=str(default_tok_path) if isinstance(default_tok_path, str) else None,
            default_tok_repo=str(default_tok_repo) if isinstance(default_tok_repo, str) else None,
        )
        for index, raw in enumerate(data["variants"])
        if isinstance(raw, Mapping)
    ]
    if not variants:
        raise ArtifactError(f"{HUB_INDEX_FILENAME} must define at least one variant.")
    return variants, {
        "schema": HUB_INDEX_SCHEMA,
        "model": data.get("model"),
        "default_tokenizer_path": default_tok_path,
        "tokenizer_repo": default_tok_repo,
    }

def discover_repo_variants(
    client: _BaseHubClient,
    ref: ParsedModelRef,
) -> tuple[list[ArtifactVariant], dict[str, Any]]:
    """Read flagmega-hub.json on the index branch (or inspect an explicit variant branch)."""
    from flagmega.serving.registry.hub.download import _discover_explicit_variant_branch

    assert ref.repo_id is not None
    revision = ref.revision or ("master" if ref.kind == "modelscope" else "main")
    try:
        raw_index = client.read_bytes(ref.repo_id, HUB_INDEX_FILENAME, revision=revision)
    except ArtifactError as index_error:
        if not ref.explicit_revision:
            raise ArtifactError(
                f"Repository {ref.repo_id!r} (branch {revision!r}) is missing {HUB_INDEX_FILENAME}. "
                f"Publish {HUB_INDEX_FILENAME} ({HUB_INDEX_SCHEMA}) on {revision!r} listing each "
                "hardware/dtype variant's branch in 'revision'."
            ) from index_error
        return _discover_explicit_variant_branch(client, ref, revision, index_error)

    try:
        parsed = json.loads(raw_index.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ArtifactError(f"Invalid JSON in {HUB_INDEX_FILENAME} on {ref.repo_id}@{revision}: {error}") from error
    return parse_hub_index(parsed)

__all__ = [
    "ArtifactVariant",
    "DownloadedArtifact",
    "HUB_INDEX_FILENAME",
    "HUB_INDEX_SCHEMA",
    "HuggingFaceHubClient",
    "ModelScopeHubClient",
    "ParsedModelRef",
    "discover_repo_variants",
    "download_hub_artifact",
    "parse_hub_index",
    "parse_model_ref",
    "verify_artifact_directory",
]
