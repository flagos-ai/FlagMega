# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hexagon serving providers (GGML server session & multi-part pipeline backend)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flagmega.artifacts.serve.manifest import ServeExportResult
from flagmega.serving.core.providers import ServeProvider, register_serve_provider
from flagmega.serving.providers.hexagon.ggml_manifest import HEXAGON_GGML_BACKEND as HEXAGON_GGML_BACKEND
from flagmega.serving.providers.hexagon.ggml_manifest import HEXAGON_GGML_SERVE_SCHEMA as HEXAGON_GGML_SERVE_SCHEMA
from flagmega.serving.providers.hexagon.ggml_manifest import _canonical_files_digest as _canonical_files_digest
from flagmega.serving.providers.hexagon.ggml_manifest import is_hexagon_ggml_manifest as is_hexagon_ggml_manifest
from flagmega.serving.providers.hexagon.ggml_manifest import (
    verify_hexagon_ggml_artifact as verify_hexagon_ggml_artifact,
)
from flagmega.serving.providers.hexagon.ggml_pack import export_hexagon_ggml_artifact as export_hexagon_ggml_artifact
from flagmega.serving.providers.hexagon.ggml_session import HexagonGgmlServerSession as HexagonGgmlServerSession
from flagmega.serving.providers.hexagon.pipeline_backend import HexagonPipelineBackend as HexagonPipelineBackend


def is_unpacked_hexagon_runtime_bundle(source_dir: str | Path) -> bool:
    """Return True for an unpacked Hexagon runtime bundle (``release.json`` without ``artifact.json``)."""
    src = Path(source_dir).expanduser().resolve()
    return src.is_dir() and (src / "release.json").is_file() and not (src / "artifact.json").is_file()


def _export_hexagon_provider(
    src: Path,
    output_dir: str | Path,
    *,
    resolve_hardware: Any,
    hardware: str | None = None,
    quantization: str | None = None,
    gguf_path: str | Path | None = None,
    gguf_sha256: str | None = None,
    model_family: str | None = None,
    parameter_size: str | None = None,
    hardlink_gguf: bool = True,
    verify: bool = True,
) -> ServeExportResult:
    profile = resolve_hardware(hardware=hardware or "qualcomm-x2-elite-extreme")
    return export_hexagon_ggml_artifact(
        src,
        output_dir,
        hardware=profile.hardware,
        quantization=quantization,
        gguf_path=gguf_path,
        gguf_sha256=gguf_sha256,
        target=profile.target,
        model_family=model_family,
        parameter_size=parameter_size,
        hardlink_gguf=hardlink_gguf,
        verify=verify,
    )


def _open_hexagon_ggml_session(record: Any, config: Any) -> Any:
    return HexagonGgmlServerSession.load(
        record.artifact_dir,
        gguf_override=config.checkpoint_override,
        ctx_size=config.ctx_size,
        trust_verified=config.fast_load,
    )


def _verify_hexagon_for_cli(path: Path, *, verify_payloads: bool = True) -> dict[str, Any]:
    manifest = verify_hexagon_ggml_artifact(path, verify_payloads=verify_payloads)
    return {
        "input_semantic_hash": manifest.get("artifact_semantic_hash"),
        "artifact": manifest,
        "module": None,
    }


def _publish_result_for_hexagon(src: Path, manifest: dict[str, Any], *, verify: bool) -> ServeExportResult:
    if verify:
        verify_hexagon_ggml_artifact(src, verify_payloads=True, trust_verified=False)
    all_files = [p for p in src.rglob("*") if p.is_file()]
    gguf_info = (manifest.get("runtime") or {}).get("gguf") or {}
    return ServeExportResult(
        source_dir=src,
        output_dir=src,
        file_count=len(all_files),
        total_bytes=sum(p.stat().st_size for p in all_files),
        manifest_bytes=(src / "artifact.json").stat().st_size,
        rdata_bytes=int(gguf_info.get("bytes") or 0),
        artifact_schema=HEXAGON_GGML_SERVE_SCHEMA,
    )


def _artifact_target(artifact: Path) -> str | None:
    manifest = Path(artifact) / "artifact.json"
    return json.loads(manifest.read_text()).get("target") if manifest.is_file() else None


def _matches_hexagon_chat(parts: Any, args: Any) -> bool:
    return bool(parts) and str(_artifact_target(parts[0])).startswith("hexagon-")


def _open_hexagon_chat(parts: Any, args: Any, sampling: Any, *, workers: Any) -> Any:
    if len(parts) > 1 or args.prefill_artifact:
        prefill = [Path(part) for part in args.prefill_artifact.split(",")] if args.prefill_artifact else []
        return HexagonPipelineBackend.load(parts, prefill=prefill, sampling=sampling)
    from flagmega.serving.backends.artifact import ArtifactBackend

    load_options: dict[str, Any] = {
        "device": "hexagon:0" if args.device == "cuda:0" else args.device,
        "sampling": sampling,
        "cuda_graph": False,
        "warmups": args.warmups,
    }
    if args.fast_load:
        load_options["trust_verified"] = True
    if workers is not None:
        load_options["worker_count"] = workers
    return ArtifactBackend.load(args.artifact, **load_options)


def register_hexagon_providers() -> None:
    register_serve_provider(
        ServeProvider(
            name=HEXAGON_GGML_BACKEND,
            matches_manifest=is_hexagon_ggml_manifest,
            matches_unpacked=is_unpacked_hexagon_runtime_bundle,
            matches_record=lambda record: record.backend == HEXAGON_GGML_BACKEND,
            verify_artifact=verify_hexagon_ggml_artifact,
            verify_cli=_verify_hexagon_for_cli,
            export_artifact=_export_hexagon_provider,
            publish_result=_publish_result_for_hexagon,
            open_session=_open_hexagon_ggml_session,
            supports_prefill_artifacts=False,
            supports_speculative_export=False,
        ),
    )
    register_serve_provider(
        ServeProvider(
            name="hexagon-pipeline",
            matches_chat_parts=_matches_hexagon_chat,
            open_chat_backend=_open_hexagon_chat,
        ),
    )


__all__ = [
    "HEXAGON_GGML_BACKEND",
    "HEXAGON_GGML_SERVE_SCHEMA",
    "HexagonGgmlServerSession",
    "HexagonPipelineBackend",
    "_canonical_files_digest",
    "_publish_result_for_hexagon",
    "_verify_hexagon_for_cli",
    "export_hexagon_ggml_artifact",
    "is_hexagon_ggml_manifest",
    "is_unpacked_hexagon_runtime_bundle",
    "register_hexagon_providers",
    "verify_hexagon_ggml_artifact",
]
