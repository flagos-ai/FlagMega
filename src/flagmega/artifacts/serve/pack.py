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


def _resolve_asset_registry(assets: ServeAssetRegistry | None) -> ServeAssetRegistry:
    """Compose optional custom asset plugins over the built-in serve asset plugins."""
    if assets is None:
        return DEFAULT_SERVE_ASSETS
    composed = ServeAssetRegistry()
    for plugin in DEFAULT_SERVE_ASSETS.all_plugins():
        composed.register(plugin)
    for plugin in assets.all_plugins():
        composed.register(plugin)
    return composed


def _copy_shared_auxiliary_assets(
    src_root: Path,
    dst_root: Path,
    manifest: Mapping[str, Any],
    asset_registry: ServeAssetRegistry,
) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    handled_keys: set[str] = set()
    for asset_plugin in asset_registry.all_plugins():
        if asset_plugin.copy_shared_assets is not None:
            asset_plugin.copy_shared_assets(src_root, dst_root, manifest, files, record_copied_asset)
            if asset_plugin.manifest_key:
                handled_keys.add(asset_plugin.manifest_key)
    for required_key in ("expert_bank", "host_staging"):
        if manifest.get(required_key) is not None and required_key not in handled_keys:
            raise ArtifactError(
                f"Serve artifact source declares {required_key!r} but no ServeAssetPlugin is registered for it."
            )
    return files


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
    asset_registry = _resolve_asset_registry(assets)

    src_root = Path(source_dir).expanduser().resolve()
    dst_root = Path(output_dir).expanduser().resolve()
    assert_disjoint_paths(dst_root, [src_root, *(Path(p[1]) for p in extra_cpp_programs)])

    backend = str(source_manifest.get("codegen_backend") or "triton")
    plugin = backend_registry.get(backend)
    if plugin is None:
        raise ArtifactError(f"Unsupported serve artifact backend {backend!r}.")

    prepared_dflash2 = None
    if dflash2_checkpoint is not None:
        dflash2_plugin = asset_registry.get("dflash2")
        if dflash2_plugin is None or dflash2_plugin.prepare_sources is None or dflash2_plugin.attach_assets is None:
            raise ArtifactError("DFlash2 serve asset plugin is not registered.")
        prepared_dflash2 = (
            dflash2_plugin,
            dflash2_plugin.prepare_sources(
                dflash2_checkpoint, dflash2_vocab, dst_root, source_manifest,
                anchor_module, multi_bucket_package, assert_disjoint_paths,
            ),
        )

    is_multi_program_bundle = bool(extra_cpp_programs)
    if is_multi_program_bundle and plugin.write_multi_program_bundle is None:
        raise ArtifactError(f"Multi-program serve bundles are not supported for backend {backend!r}.")

    dst_root.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{dst_root.name}.staging-", dir=dst_root.parent))
    try:
        files = _copy_shared_auxiliary_assets(src_root, stage_dir, source_manifest, asset_registry)
        plugin.copy_binary_assets(
            src_root, stage_dir, source_manifest, files,
            multi_bucket_package=multi_bucket_package, skip_primary_library=is_multi_program_bundle,
        )

        if is_multi_program_bundle:
            assert plugin.write_multi_program_bundle is not None
            result = plugin.write_multi_program_bundle(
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
                backends=backend_registry,
                assets=asset_registry,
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
        for asset_plugin in asset_registry.all_plugins():
            key = asset_plugin.manifest_key
            if key and key in source_manifest:
                out_manifest[key] = source_manifest[key]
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
                if plugin.finalize_codegen is not None:
                    plugin.finalize_codegen(codegen, files)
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
            if plugin.finalize_codegen is not None:
                plugin.finalize_codegen(stripped, files)
            out_manifest["codegen"] = stripped
            out_manifest["serve_ir"] = serve_ir
            out_manifest["serve_plan"] = serve_plan

        if prepared_dflash2 is not None:
            dflash2_plugin, dflash2_args = prepared_dflash2
            assert dflash2_plugin.attach_assets is not None
            dflash2_plugin.attach_assets(stage_dir, out_manifest, anchor_module.metadata, *dflash2_args)

        manifest_path = stage_dir / "artifact.json"
        compact_text = json.dumps(_plain_json(out_manifest), sort_keys=True, separators=(",", ":"))
        tmp_manifest = stage_dir / ".artifact.json.compact.tmp"
        tmp_manifest.write_text(compact_text, encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)

        if verify:
            verify_serve_artifact(
                stage_dir,
                verify_payloads=True,
                trust_verified=False,
                backends=backend_registry,
                assets=asset_registry,
            )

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
