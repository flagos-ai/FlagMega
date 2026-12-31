# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pack and extend multi-program native C++ serving bundles."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.artifacts.core.files import link_or_copy
from flagmega.artifacts.core.manifest import hash_file, resolve_artifact_path
from flagmega.artifacts.core.registry import (
    DEFAULT_SERVE_ASSETS,
    ServeAssetRegistry,
    ServeBackendPlugin,
    ServeBackendRegistry,
)
from flagmega.artifacts.serve.backends.cpp.state import _validate_cpp_bundle_compatibility
from flagmega.artifacts.serve.backends.cpp.verify import (
    _cpp_always_hash_libraries,
    _require_cpp_bundle_staging,
    _verify_cpp_serve_layout,
)
from flagmega.artifacts.serve.manifest import (
    SERVE_ARTIFACT_SCHEMA,
    ServeExportResult,
    ServeIRModuleProxy,
    _plain_json,
    _program_token_count,
    _validate_prog_id,
)
from flagmega.artifacts.serve.program import _extract_serve_ir_and_plan, _strip_codegen_for_serve
from flagmega.artifacts.serve.rdata import (
    _common_leading_rdata_bytes,
    _copy_slice_and_hash,
    _hash_slice,
    _verify_source_rdata_for_split,
)
from flagmega.artifacts.serve.staging import (
    assert_disjoint_paths,
    record_copied_asset,
    replace_directory_atomically,
)
from flagmega.artifacts.serve.verify import verify_serve_artifact
from flagmega.errors import ArtifactError


def _copy_cpp_assets(
    src_root: Path,
    dst_root: Path,
    manifest: Mapping[str, Any],
    files: dict[str, dict[str, Any]],
    *,
    multi_bucket_package: Any | None = None,
    skip_primary_library: bool = False,
) -> dict[str, dict[str, Any]]:
    if not skip_primary_library:
        entries = (
            (manifest,)
            if multi_bucket_package is None
            else tuple(bucket.manifest for bucket in multi_bucket_package.buckets)
        )
        for entry in entries:
            codegen = entry.get("codegen") or {}
            lib = codegen.get("library")
            if not isinstance(lib, str) or not lib:
                raise ArtifactError("C++ artifact codegen descriptor names no built library.")
            lib_sha = codegen.get("library_sha256")
            if not isinstance(lib_sha, str) or len(lib_sha) != 64:
                sections = {s["name"]: s for s in entry.get("sections") or () if isinstance(s, Mapping)}
                lib_sha = sections.get("codegen.library", {}).get("sha256")
            record_copied_asset(src_root, dst_root, files, lib, lib_sha)
    return files


def _write_cpp_bundle_serve_artifact(
    decode_src_root: Path,
    dst_root: Path,
    *,
    source_manifest: Mapping[str, Any],
    decode_module: Any,
    decode_facts: Mapping[str, Any],
    extra_cpp_programs: Sequence[tuple[str, Path, Mapping[str, Any], Any, Mapping[str, Any]]],
    files: dict[str, dict[str, Any]],
    artifact_semantic_hash: str,
    verify: bool,
    trust_verified: bool = False,
    backends: ServeBackendRegistry | None = None,
    assets: ServeAssetRegistry | None = None,
) -> ServeExportResult:
    target = str(source_manifest.get("target") or "")
    decode_tokens = _program_token_count(decode_module)
    if decode_tokens != 1:
        raise ArtifactError(f"Primary serve artifact must be single-token decode (T=1), got T={decode_tokens}.")

    entries = [
        (f"s{decode_tokens}", decode_src_root, source_manifest, decode_module, decode_facts),
        *extra_cpp_programs,
    ]
    seen_tokens: set[int] = set()
    seen_ids: set[str] = set()
    for prog_id, prog_src, prog_manifest, prog_module, _ in entries:
        _validate_prog_id(prog_id)
        if prog_id in seen_ids:
            raise ArtifactError(f"Duplicate program id {prog_id!r} in C++ serve bundle.")
        seen_ids.add(prog_id)
        if str(prog_manifest.get("codegen_backend") or "") != "cpp":
            raise ArtifactError(f"Program {prog_id!r} must use codegen_backend='cpp'.")
        if str(prog_manifest.get("target") or "") != target:
            raise ArtifactError(f"Program {prog_id!r} target differs from decode target {target!r}.")
        tokens = _program_token_count(prog_module)
        if tokens in seen_tokens:
            raise ArtifactError(f"Duplicate token count T={tokens} in C++ serve bundle.")
        seen_tokens.add(tokens)
        if prog_src != decode_src_root:
            _validate_cpp_bundle_compatibility(
                decode_module, prog_module, prog_id, tokens,
                decode_manifest=source_manifest, prog_manifest=prog_manifest,
            )
    _require_cpp_bundle_staging(source_manifest)
    indices = [
        _verify_source_rdata_for_split(prog_id, prog_src, trust_verified=trust_verified)
        for prog_id, prog_src, _, _, _ in entries
    ]

    leading_nbytes = _common_leading_rdata_bytes(indices, granularity=2 << 20)
    if leading_nbytes <= 0:
        raise ArtifactError(
            "Programs in a C++ serve bundle must share leading readonly weights; compile from one checkpoint."
        )

    decode_image = resolve_artifact_path(decode_src_root / "assets", str(indices[0]["image"]))
    leading_rel = "assets/rdata_leading.bin"
    leading_dst = resolve_artifact_path(dst_root, leading_rel)
    leading_sha = _copy_slice_and_hash(decode_image, leading_dst, 0, leading_nbytes)
    files[leading_rel] = {"nbytes": leading_nbytes, "sha256": leading_sha}
    shared_leading_desc = {"path": leading_rel, "nbytes": leading_nbytes, "sha256": leading_sha}

    out_programs: list[dict[str, Any]] = []
    total_rdata_bytes = leading_nbytes
    decode_entry_payload: dict[str, Any] | None = None

    for (prog_id, prog_src, prog_manifest, prog_module, prog_facts), index in zip(entries, indices, strict=True):
        tokens = _program_token_count(prog_module)
        prog_image = resolve_artifact_path(prog_src / "assets", str(index["image"]))
        seg_nbytes = int(index.get("segment_nbytes", index["nbytes"]))
        if seg_nbytes < leading_nbytes:
            raise ArtifactError(f"Program {prog_id!r} readonly image is smaller than shared leading extent.")
        if prog_src != decode_src_root and _hash_slice(prog_image, 0, leading_nbytes) != leading_sha:
            raise ArtifactError(f"Program {prog_id!r} leading readonly weights differ from decode program.")

        tail_nbytes = seg_nbytes - leading_nbytes
        tail_rel = f"programs/{prog_id}/rdata_tail.bin"
        tail_dst = resolve_artifact_path(dst_root, tail_rel)
        tail_sha = _copy_slice_and_hash(prog_image, tail_dst, leading_nbytes, tail_nbytes)
        files[tail_rel] = {"nbytes": tail_nbytes, "sha256": tail_sha}
        total_rdata_bytes += tail_nbytes

        codegen = dict(prog_manifest["codegen"])
        src_lib = resolve_artifact_path(prog_src, str(codegen["library"]))
        dst_lib_rel = f"programs/{prog_id}/libflagmega_generated.so"
        dst_lib = resolve_artifact_path(dst_root, dst_lib_rel)
        link_or_copy(src_lib, dst_lib)
        lib_sha = hash_file(dst_lib)
        expected_lib_sha = codegen.get("library_sha256")
        if isinstance(expected_lib_sha, str) and len(expected_lib_sha) == 64 and lib_sha != expected_lib_sha:
            raise ArtifactError(f"Program {prog_id!r} library SHA-256 differs from its source manifest.")
        files[dst_lib_rel] = {"nbytes": dst_lib.stat().st_size, "sha256": lib_sha}

        stripped_codegen = _strip_codegen_for_serve(codegen, prog_facts)
        stripped_codegen["library"] = dst_lib_rel
        stripped_codegen["library_sha256"] = lib_sha

        serve_ir, serve_plan = _extract_serve_ir_and_plan(
            prog_module, zeroed_views=prog_facts.get("zeroed_views"),
        )
        prog_payload = {
            "id": prog_id,
            "tokens": tokens,
            "semantic_hash": str(prog_manifest["semantic_hash"]),
            "launch_contract_sha256": str(prog_manifest.get("launch_contract_sha256") or ""),
            "target": target,
            "status": "executable",
            "codegen_backend": "cpp",
            "rdata": {
                "leading_image": leading_rel,
                "leading_nbytes": leading_nbytes,
                "leading_sha256": leading_sha,
                "tail_image": tail_rel,
                "tail_nbytes": tail_nbytes,
                "tail_sha256": tail_sha,
                "segment_nbytes": seg_nbytes,
                "nbytes": seg_nbytes,
            },
            "codegen": stripped_codegen,
            "serve_ir": serve_ir,
            "serve_plan": serve_plan,
        }
        out_programs.append(prog_payload)
        if tokens == 1:
            decode_entry_payload = prog_payload

    assert decode_entry_payload is not None
    out_manifest: dict[str, Any] = {
        "schema": SERVE_ARTIFACT_SCHEMA,
        "status": "executable",
        "target": target,
        "codegen_backend": "cpp",
        "artifact_semantic_hash": str(artifact_semantic_hash),
        "decode_program_id": decode_entry_payload["id"],
        "shared_leading_rdata": shared_leading_desc,
        "shared_readonly": {
            "leading_image": leading_rel,
            "nbytes": total_rdata_bytes,
            "leading_nbytes": leading_nbytes,
            "sha256": leading_sha,
        },
        "files": files,
        "programs": out_programs,
        "semantic_hash": decode_entry_payload["semantic_hash"],
        "launch_contract_sha256": decode_entry_payload["launch_contract_sha256"],
        "codegen": decode_entry_payload["codegen"],
        "serve_ir": decode_entry_payload["serve_ir"],
        "serve_plan": decode_entry_payload["serve_plan"],
    }
    asset_registry = assets if assets is not None else DEFAULT_SERVE_ASSETS
    for asset_plugin in asset_registry.all_plugins():
        shared_key = asset_plugin.manifest_key
        if shared_key and shared_key in source_manifest:
            out_manifest[shared_key] = source_manifest[shared_key]

    manifest_path = dst_root / "artifact.json"
    compact_text = json.dumps(_plain_json(out_manifest), sort_keys=True, separators=(",", ":"))
    tmp_manifest = dst_root / ".artifact.json.compact.tmp"
    tmp_manifest.write_text(compact_text, encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)

    if verify:
        verify_serve_artifact(
            dst_root, verify_payloads=True, trust_verified=False, backends=backends, assets=asset_registry,
        )

    all_files = [p for p in dst_root.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in all_files)
    return ServeExportResult(
        source_dir=decode_src_root,
        output_dir=dst_root,
        file_count=len(all_files),
        total_bytes=total_bytes,
        manifest_bytes=manifest_path.stat().st_size,
        rdata_bytes=total_rdata_bytes,
    )


def extend_cpp_serve_bundle(
    source_bundle_dir: str | Path,
    output_dir: str | Path,
    *,
    existing_manifest: Mapping[str, Any],
    extra_cpp_programs: Sequence[tuple[str, Path, Mapping[str, Any], Any, Mapping[str, Any]]],
    verify: bool = True,
    trust_verified: bool = False,
) -> ServeExportResult:
    """Append additional fixed-T C++ prefill programs to an existing C++ serve bundle."""
    src_root = Path(source_bundle_dir).expanduser().resolve()
    dst_root = Path(output_dir).expanduser().resolve()
    assert_disjoint_paths(dst_root, [src_root, *(Path(p[1]) for p in extra_cpp_programs)])
    if existing_manifest.get("schema") != SERVE_ARTIFACT_SCHEMA or existing_manifest.get("codegen_backend") != "cpp":
        raise ArtifactError("Only C++ flagmega.serve-artifact/v1 bundles can be extended with --prefill-artifact.")
    if "programs" not in existing_manifest or not isinstance(existing_manifest.get("shared_leading_rdata"), Mapping):
        raise ArtifactError("Source C++ serve artifact must be a multi-program bundle with shared_leading_rdata.")
    _require_cpp_bundle_staging(existing_manifest)
    if not extra_cpp_programs:
        raise ArtifactError("At least one --prefill-artifact is required to extend a C++ serve bundle.")

    dst_root.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{dst_root.name}.staging-", dir=dst_root.parent))
    try:
        target = str(existing_manifest.get("target") or "")
        leading_desc = dict(existing_manifest["shared_leading_rdata"])
        leading_rel = str(leading_desc["path"])
        leading_nbytes = int(leading_desc["nbytes"])
        leading_sha = str(leading_desc["sha256"])

        files: dict[str, dict[str, Any]] = {}
        for rel_path, desc in (existing_manifest.get("files") or {}).items():
            src_file = resolve_artifact_path(src_root, str(rel_path))
            dst_file = resolve_artifact_path(stage_dir, str(rel_path))
            link_or_copy(src_file, dst_file)
            files[str(rel_path)] = {"nbytes": int(desc["nbytes"]), "sha256": str(desc["sha256"])}

        out_programs: list[dict[str, Any]] = [dict(p) for p in existing_manifest["programs"]]
        seen_tokens = {int(p["tokens"]) for p in out_programs}
        seen_ids = {str(p.get("id") or "") for p in out_programs}
        total_rdata_bytes = int((existing_manifest.get("shared_readonly") or {}).get("nbytes", leading_nbytes))
        decode_id = str(existing_manifest.get("decode_program_id") or "")
        decode_data = next((p for p in out_programs if str(p.get("id") or "") == decode_id), None)
        if decode_data is None:
            raise ArtifactError("Source C++ serve bundle has no valid decode program.")
        decode_proxy = ServeIRModuleProxy(decode_data["serve_ir"], decode_data["serve_plan"])

        for prog_id, prog_src, prog_manifest, prog_module, prog_facts in extra_cpp_programs:
            _validate_prog_id(prog_id)
            if prog_id in seen_ids:
                raise ArtifactError(f"Duplicate program id {prog_id!r} in C++ serve bundle.")
            seen_ids.add(prog_id)
            if str(prog_manifest.get("codegen_backend") or "") != "cpp":
                raise ArtifactError(f"Program {prog_id!r} must use codegen_backend='cpp'.")
            if str(prog_manifest.get("target") or "") != target:
                raise ArtifactError(f"Program {prog_id!r} target differs from bundle target {target!r}.")
            tokens = _program_token_count(prog_module)
            if tokens in seen_tokens:
                raise ArtifactError(f"Duplicate token count T={tokens} in C++ serve bundle.")
            seen_tokens.add(tokens)
            _validate_cpp_bundle_compatibility(
                decode_proxy, prog_module, prog_id, tokens,
                decode_manifest=existing_manifest, prog_manifest=prog_manifest,
            )

            index = _verify_source_rdata_for_split(prog_id, prog_src, trust_verified=trust_verified)
            prog_image = resolve_artifact_path(prog_src / "assets", str(index["image"]))
            seg_nbytes = int(index.get("segment_nbytes", index["nbytes"]))
            if seg_nbytes < leading_nbytes:
                raise ArtifactError(f"Program {prog_id!r} readonly image is smaller than bundle leading extent.")
            if _hash_slice(prog_image, 0, leading_nbytes) != leading_sha:
                raise ArtifactError(f"Program {prog_id!r} leading readonly weights differ from the existing bundle.")

            tail_nbytes = seg_nbytes - leading_nbytes
            tail_rel = f"programs/{prog_id}/rdata_tail.bin"
            tail_dst = resolve_artifact_path(stage_dir, tail_rel)
            tail_sha = _copy_slice_and_hash(prog_image, tail_dst, leading_nbytes, tail_nbytes)
            files[tail_rel] = {"nbytes": tail_nbytes, "sha256": tail_sha}
            total_rdata_bytes += tail_nbytes

            codegen = dict(prog_manifest["codegen"])
            src_lib = resolve_artifact_path(prog_src, str(codegen["library"]))
            dst_lib_rel = f"programs/{prog_id}/libflagmega_generated.so"
            dst_lib = resolve_artifact_path(stage_dir, dst_lib_rel)
            link_or_copy(src_lib, dst_lib)
            lib_sha = hash_file(dst_lib)
            expected_lib_sha = codegen.get("library_sha256")
            if isinstance(expected_lib_sha, str) and len(expected_lib_sha) == 64 and lib_sha != expected_lib_sha:
                raise ArtifactError(f"Program {prog_id!r} library SHA-256 differs from its source manifest.")
            files[dst_lib_rel] = {"nbytes": dst_lib.stat().st_size, "sha256": lib_sha}

            stripped_codegen = _strip_codegen_for_serve(codegen, prog_facts)
            stripped_codegen["library"] = dst_lib_rel
            stripped_codegen["library_sha256"] = lib_sha

            serve_ir, serve_plan = _extract_serve_ir_and_plan(
                prog_module, zeroed_views=prog_facts.get("zeroed_views"),
            )
            out_programs.append({
                "id": prog_id,
                "tokens": tokens,
                "semantic_hash": str(prog_manifest["semantic_hash"]),
                "launch_contract_sha256": str(prog_manifest.get("launch_contract_sha256") or ""),
                "target": target,
                "status": "executable",
                "codegen_backend": "cpp",
                "rdata": {
                    "leading_image": leading_rel,
                    "leading_nbytes": leading_nbytes,
                    "leading_sha256": leading_sha,
                    "tail_image": tail_rel,
                    "tail_nbytes": tail_nbytes,
                    "tail_sha256": tail_sha,
                    "segment_nbytes": seg_nbytes,
                    "nbytes": seg_nbytes,
                },
                "codegen": stripped_codegen,
                "serve_ir": serve_ir,
                "serve_plan": serve_plan,
            })

        out_programs.sort(key=lambda item: int(item["tokens"]))
        out_manifest = dict(existing_manifest)
        out_manifest["files"] = files
        out_manifest["programs"] = out_programs
        out_manifest["shared_readonly"] = {
            "leading_image": leading_rel,
            "nbytes": total_rdata_bytes,
            "leading_nbytes": leading_nbytes,
            "sha256": leading_sha,
        }

        manifest_path = stage_dir / "artifact.json"
        compact_text = json.dumps(_plain_json(out_manifest), sort_keys=True, separators=(",", ":"))
        tmp_manifest = stage_dir / ".artifact.json.compact.tmp"
        tmp_manifest.write_text(compact_text, encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)

        if verify:
            verify_serve_artifact(stage_dir, verify_payloads=True, trust_verified=False)

        all_files = [p for p in stage_dir.rglob("*") if p.is_file()]
        total_bytes = sum(p.stat().st_size for p in all_files)
        manifest_bytes = manifest_path.stat().st_size
        replace_directory_atomically(stage_dir, dst_root)
        return ServeExportResult(
            source_dir=src_root,
            output_dir=dst_root,
            file_count=len(all_files),
            total_bytes=total_bytes,
            manifest_bytes=manifest_bytes,
            rdata_bytes=total_rdata_bytes,
        )
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def _finalize_cpp_codegen(codegen: dict[str, Any], files: Mapping[str, Mapping[str, Any]]) -> None:
    lib_rel = str(codegen.get("library") or "")
    if lib_rel in files:
        codegen["library_sha256"] = str(files[lib_rel]["sha256"])


CPP_SERVE_BACKEND_PLUGIN = ServeBackendPlugin(
    backend="cpp",
    copy_binary_assets=_copy_cpp_assets,
    always_hash_files=_cpp_always_hash_libraries,
    required_files=lambda _manifest: (),
    verify_layout=_verify_cpp_serve_layout,
    finalize_codegen=_finalize_cpp_codegen,
    write_multi_program_bundle=_write_cpp_bundle_serve_artifact,
)


def register_cpp_serve_backend(registry: ServeBackendRegistry) -> None:
    registry.register(CPP_SERVE_BACKEND_PLUGIN)


__all__ = [
    "CPP_SERVE_BACKEND_PLUGIN",
    "_write_cpp_bundle_serve_artifact",
    "extend_cpp_serve_bundle",
    "register_cpp_serve_backend",
]
