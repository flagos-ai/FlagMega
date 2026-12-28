# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Package serve artifacts with verified compiler-produced binaries."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.artifacts.core.registry import (
    DEFAULT_SERVE_ASSETS,
    DEFAULT_SERVE_BACKENDS,
    ServeAssetRegistry,
    ServeBackendRegistry,
)
from flagmega.artifacts.serve.backends.cpp.pack import _write_cpp_bundle_serve_artifact
from flagmega.artifacts.serve.manifest import SERVE_ARTIFACT_SCHEMA, ServeExportResult, _plain_json
from flagmega.artifacts.serve.program import _extract_serve_ir_and_plan, _strip_codegen_for_serve
from flagmega.artifacts.serve.rdata import materialize_dense_rdata
from flagmega.artifacts.serve.staging import (
    assert_disjoint_paths,
    record_copied_asset,
    replace_directory_atomically,
)
from flagmega.artifacts.serve.verify import verify_serve_artifact
from flagmega.errors import ArtifactError


def _copy_shared_auxiliary_assets(
    src_root: Path,
    dst_root: Path,
    manifest: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    bank = manifest.get("expert_bank")
    if isinstance(bank, Mapping):
        for key in ("packing_manifest", "manifest"):
            if isinstance(bank.get(key), str):
                record_copied_asset(src_root, dst_root, files, bank[key], bank.get("manifest_sha256"))
        for root_desc in (bank.get("roots") or {}).values():
            if isinstance(root_desc, Mapping) and isinstance(root_desc.get("path"), str):
                record_copied_asset(src_root, dst_root, files, root_desc["path"], root_desc.get("sha256"))

    host_staging = manifest.get("host_staging")
    if isinstance(host_staging, Mapping):
        for source in host_staging.get("sources") or ():
            if isinstance(source, Mapping) and isinstance(source.get("path"), str):
                record_copied_asset(src_root, dst_root, files, source["path"], source.get("sha256"))
    return files


def _dflash2_export_sources(checkpoint, vocab, dst_root, source_manifest, anchor_module, package):
    if checkpoint is None:
        return None
    if (
        source_manifest.get("codegen_backend") != "triton"
        or package is None
        or not any(bucket.manifest.get("role") == "speculative_verify" for bucket in package.buckets)
    ):
        raise ArtifactError("DFlash2 export requires a compiled Triton speculative verification artifact.")
    checkpoint = checkpoint.resolve()
    resolved_vocab = vocab.resolve() if vocab is not None else (checkpoint / "draft_vocab.txt").resolve()
    sources = [checkpoint]
    if resolved_vocab.is_file():
        sources.append(resolved_vocab)
    else:
        resolved_vocab = None
    if target_checkpoint := anchor_module.metadata.get("checkpoint_path"):
        sources.append(Path(target_checkpoint))
    assert_disjoint_paths(dst_root, sources)
    return checkpoint, resolved_vocab


def write_serve_artifact(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    source_manifest: Mapping[str, Any],
    anchor_module: Any,
    multi_bucket_package: Any | None,
    bucket_runtime_facts: Mapping[str, Mapping[str, Any]],
    artifact_semantic_hash: str,
    extra_cpp_programs: Sequence[tuple[str, Path, Mapping[str, Any], Any, Mapping[str, Any]]] = (),
    dflash2_checkpoint: Path | None = None,
    dflash2_vocab: Path | None = None,
    verify: bool = True,
    trust_verified: bool = False,
    backends: ServeBackendRegistry | None = None,
    assets: ServeAssetRegistry | None = None,
) -> ServeExportResult:
    """Write a minimal verified serve-only binary artifact (flagmega.serve-artifact/v1)."""
    backend_registry = backends if backends is not None else DEFAULT_SERVE_BACKENDS
    asset_registry = assets if assets is not None else DEFAULT_SERVE_ASSETS

    src_root = Path(source_dir).expanduser().resolve()
    dst_root = Path(output_dir).expanduser().resolve()
    assert_disjoint_paths(dst_root, [src_root, *(Path(p[1]) for p in extra_cpp_programs)])

    backend = str(source_manifest.get("codegen_backend") or "triton")
    plugin = backend_registry.get(backend)
    if plugin is None:
        raise ArtifactError(f"Unsupported serve artifact backend {backend!r}.")

    dflash2 = _dflash2_export_sources(
        dflash2_checkpoint, dflash2_vocab, dst_root, source_manifest, anchor_module, multi_bucket_package,
    )
    is_cpp_bundle = backend == "cpp" and bool(extra_cpp_programs)
    if extra_cpp_programs and backend != "cpp":
        raise ArtifactError("Multi-program serve bundles are only supported for the C++ backend.")

    dst_root.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{dst_root.name}.staging-", dir=dst_root.parent))
    try:
        files = _copy_shared_auxiliary_assets(src_root, stage_dir, source_manifest)
        plugin.copy_binary_assets(
            src_root, stage_dir, source_manifest, files,
            multi_bucket_package=multi_bucket_package, skip_primary_library=is_cpp_bundle,
        )

        if is_cpp_bundle:
            result = _write_cpp_bundle_serve_artifact(
                src_root,
                stage_dir,
                source_manifest=source_manifest,
                decode_module=anchor_module,
                decode_facts=bucket_runtime_facts.get("single", {}),
                extra_cpp_programs=extra_cpp_programs,
                files=files,
                artifact_semantic_hash=artifact_semantic_hash,
                verify=verify,
                trust_verified=trust_verified,
            )
            replace_directory_atomically(stage_dir, dst_root)
            return ServeExportResult(
                source_dir=result.source_dir,
                output_dir=dst_root,
                file_count=result.file_count,
                total_bytes=result.total_bytes,
                manifest_bytes=result.manifest_bytes,
                rdata_bytes=result.rdata_bytes,
            )

        shared_readonly = source_manifest.get("shared_readonly") or source_manifest.get("rdata")
        dense_rdata_desc = None
        if isinstance(shared_readonly, Mapping):
            dense_rdata_desc = materialize_dense_rdata(
                src_root / "assets",
                stage_dir / "assets" / "rdata.bin",
                anchor_module,
                chip=0,
                trust_verified=trust_verified,
            )
            files["assets/rdata.bin"] = {
                "nbytes": dense_rdata_desc["nbytes"],
                "sha256": dense_rdata_desc["sha256"],
            }

        out_manifest: dict[str, Any] = {
            "schema": SERVE_ARTIFACT_SCHEMA,
            "status": "executable",
            "target": str(source_manifest.get("target") or ""),
            "codegen_backend": backend,
            "artifact_semantic_hash": str(artifact_semantic_hash),
            "files": files,
        }
        if dense_rdata_desc is not None:
            out_manifest["shared_readonly"] = dense_rdata_desc
        for shared_key in ("expert_bank", "host_staging"):
            if shared_key in source_manifest and source_manifest[shared_key] is not None:
                out_manifest[shared_key] = source_manifest[shared_key]
        if multi_bucket_package is not None:
            out_manifest["anchor_bucket_id"] = str(source_manifest["anchor_bucket_id"])
            out_manifest["max_workspace_nbytes"] = int(source_manifest["max_workspace_nbytes"])
            out_manifest["multi_bucket_abi"] = multi_bucket_package.abi
            if "shape_bucket" in source_manifest:
                out_manifest["shape_bucket"] = source_manifest["shape_bucket"]
            out_buckets = []
            for bucket in multi_bucket_package.buckets:
                bid = bucket.spec.id
                bm = bucket.manifest
                facts = bucket_runtime_facts.get(bid, {})
                serve_ir, serve_plan = _extract_serve_ir_and_plan(
                    bucket.module, zeroed_views=facts.get("zeroed_views"),
                )
                codegen = _strip_codegen_for_serve(bm["codegen"], facts)
                if backend == "cpp":
                    codegen["library_sha256"] = files[codegen["library"]]["sha256"]
                out_buckets.append({
                    "id": bid,
                    "index": int(bucket.spec.index),
                    "semantic_hash": str(bm["semantic_hash"]),
                    "launch_contract_sha256": str(bm.get("launch_contract_sha256") or ""),
                    "execution_mode": str(bm["execution_mode"]),
                    **({"role": bm["role"]} if "role" in bm else {}),
                    "ranges": bm["ranges"],
                    "dim_bounds": bm["dim_bounds"],
                    "fix_var_map": bm["fix_var_map"],
                    "runtime_dim_symbols": list(bm["runtime_dim_symbols"]),
                    "is_static_point": bool(bm["is_static_point"]),
                    "workspace_nbytes": int(bm["workspace_nbytes"]),
                    "workspace_pools": bm["workspace_pools"],
                    "target": str(bm.get("target") or source_manifest["target"]),
                    "status": "executable",
                    "codegen_backend": str(bm.get("codegen_backend") or "triton"),
                    "codegen": codegen,
                    "serve_ir": serve_ir,
                    "serve_plan": serve_plan,
                })
            out_manifest["buckets"] = out_buckets
        else:
            facts = bucket_runtime_facts.get("single", {})
            serve_ir, serve_plan = _extract_serve_ir_and_plan(
                anchor_module, zeroed_views=facts.get("zeroed_views"),
            )
            out_manifest["semantic_hash"] = str(source_manifest["semantic_hash"])
            out_manifest["launch_contract_sha256"] = str(source_manifest.get("launch_contract_sha256") or "")
            stripped = _strip_codegen_for_serve(source_manifest["codegen"], facts)
            if backend == "cpp":
                lib_rel = str(stripped.get("library") or "")
                if lib_rel in files:
                    stripped["library_sha256"] = str(files[lib_rel]["sha256"])
            out_manifest["codegen"] = stripped
            out_manifest["serve_ir"] = serve_ir
            out_manifest["serve_plan"] = serve_plan

        if dflash2 is not None:
            asset_plugin = asset_registry.get("dflash2")
            if asset_plugin is None or asset_plugin.attach_assets is None:
                raise ArtifactError("DFlash2 serve asset plugin is not registered.")
            asset_plugin.attach_assets(stage_dir, out_manifest, anchor_module.metadata, *dflash2)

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
            rdata_bytes=int(dense_rdata_desc["nbytes"]) if dense_rdata_desc is not None else 0,
        )
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


__all__ = ["write_serve_artifact"]
