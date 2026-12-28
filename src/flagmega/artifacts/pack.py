# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Package serve artifacts with verified compiler-produced binaries."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.artifacts.manifest import hash_file, resolve_artifact_path
from flagmega.artifacts.serve_manifest import SERVE_ARTIFACT_SCHEMA, ServeExportResult, _plain_json
from flagmega.artifacts.serving.serve_program import _extract_serve_ir_and_plan, _strip_codegen_for_serve
from flagmega.artifacts.speculative import add_dflash2_assets
from flagmega.errors import ArtifactError


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)

def _is_riscv_elf_header(header: bytes) -> bool:
    elf_type = int.from_bytes(header[16:18], "little")
    return (
        len(header) >= 64
        and header[:7] == b"\x7fELF\x02\x01\x01"
        and int.from_bytes(header[18:20], "little") == 243
        and elf_type == 3
    )

def _copy_binary_assets(
    src_root: Path,
    dst_root: Path,
    manifest: Mapping[str, Any],
    *,
    multi_bucket_package: Any | None = None,
    skip_primary_library: bool = False,
) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}

    def record_copied(rel_path: str, known_sha256: str | None = None) -> None:
        src = resolve_artifact_path(src_root, rel_path)
        if not src.is_file():
            raise ArtifactError(f"Missing required binary asset {rel_path!r} in {src_root}.")
        dst = resolve_artifact_path(dst_root, rel_path)
        _link_or_copy(src, dst)
        nbytes = dst.stat().st_size
        sha = known_sha256 if isinstance(known_sha256, str) and len(known_sha256) == 64 else hash_file(dst)
        files[rel_path] = {"nbytes": nbytes, "sha256": sha}

    # Expert bank assets
    bank = manifest.get("expert_bank")
    if isinstance(bank, Mapping):
        for key in ("packing_manifest", "manifest"):
            if isinstance(bank.get(key), str):
                record_copied(bank[key], bank.get("manifest_sha256"))
        for root_desc in (bank.get("roots") or {}).values():
            if isinstance(root_desc, Mapping) and isinstance(root_desc.get("path"), str):
                record_copied(root_desc["path"], root_desc.get("sha256"))

    # Host staging tables
    host_staging = manifest.get("host_staging")
    if isinstance(host_staging, Mapping):
        for source in host_staging.get("sources") or ():
            if isinstance(source, Mapping) and isinstance(source.get("path"), str):
                record_copied(source["path"], source.get("sha256"))

    if str(manifest.get("codegen_backend") or "triton") == "cpp":
        if not skip_primary_library:
            entries = (manifest,) if multi_bucket_package is None else (
                bucket.manifest for bucket in multi_bucket_package.buckets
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
                record_copied(lib, lib_sha)
        return files

    # Precompiled cubin bundle (mandatory for Triton serve-only binary artifacts)
    cubins_dir = src_root / "assets" / "cubins"
    cubin_manifest_path = cubins_dir / "manifest.json"
    cubin_blob_path = cubins_dir / "kernels.bin"
    if not cubin_manifest_path.is_file() or not cubin_blob_path.is_file():
        raise ArtifactError(
            "Minimal serve artifact requires precompiled cubins (assets/cubins/manifest.json and kernels.bin). "
            "Run `flagmega artifact precompile-cubins` first."
        )
    cubin_manifest = json.loads(cubin_manifest_path.read_text(encoding="utf-8"))
    if not cubin_manifest.get("direct_launch"):
        raise ArtifactError(
            "Precompiled cubin manifest does not have direct_launch=true; re-run `flagmega artifact precompile-cubins`."
        )
    record_copied("assets/cubins/manifest.json")
    record_copied("assets/cubins/kernels.bin", cubin_manifest.get("blob_sha256"))
    return files

def _assert_disjoint_paths(dst_root: Path, sources: Sequence[Path]) -> None:
    """Reject equal or nested output/input paths before touching any files."""
    for src in sources:
        resolved = src.expanduser().resolve()
        if dst_root == resolved or dst_root.is_relative_to(resolved) or resolved.is_relative_to(dst_root):
            raise ArtifactError(
                f"Serve artifact output directory {dst_root} must not overlap input directory {resolved}."
            )

def _replace_directory_atomically(stage_dir: Path, dst_root: Path) -> None:
    """Commit a verified staging directory into ``dst_root``, restoring any prior path on failure."""
    if not dst_root.exists() and not dst_root.is_symlink():
        os.replace(stage_dir, dst_root)
        return
    backup_dir = dst_root.parent / f".{dst_root.name}.backup-{os.getpid()}-{secrets.token_hex(4)}"
    os.replace(dst_root, backup_dir)
    try:
        os.replace(stage_dir, dst_root)
    except Exception:
        if (backup_dir.exists() or backup_dir.is_symlink()) and not dst_root.exists() and not dst_root.is_symlink():
            os.replace(backup_dir, dst_root)
        raise
    if backup_dir.is_dir() and not backup_dir.is_symlink():
        shutil.rmtree(backup_dir, ignore_errors=True)
    elif backup_dir.exists() or backup_dir.is_symlink():
        backup_dir.unlink(missing_ok=True)

def _dflash2_export_sources(checkpoint, vocab, dst_root, source_manifest, anchor_module, package):
    if checkpoint is None:
        return None
    if (source_manifest.get("codegen_backend") != "triton"
            or package is None or not any(bucket.manifest.get("role") == "speculative_verify"
                                          for bucket in package.buckets)):
        raise ArtifactError("DFlash2 export requires a compiled Triton speculative verification artifact.")
    checkpoint = checkpoint.resolve()
    resolved_vocab = (vocab.resolve() if vocab is not None else (checkpoint / "draft_vocab.txt").resolve())
    sources = [checkpoint]
    if resolved_vocab.is_file():
        sources.append(resolved_vocab)
    else:
        resolved_vocab = None
    if target_checkpoint := anchor_module.metadata.get("checkpoint_path"):
        sources.append(Path(target_checkpoint))
    _assert_disjoint_paths(dst_root, sources)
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
) -> ServeExportResult:
    """Write a minimal verified serve-only binary artifact (flagmega.serve-artifact/v1)."""
    from flagmega.artifacts.serving.pack_cpp import _write_cpp_bundle_serve_artifact
    from flagmega.artifacts.serving.serve_rdata import materialize_dense_rdata
    from flagmega.artifacts.verify import verify_serve_artifact

    src_root = Path(source_dir).expanduser().resolve()
    dst_root = Path(output_dir).expanduser().resolve()
    _assert_disjoint_paths(dst_root, [src_root, *(Path(p[1]) for p in extra_cpp_programs)])

    backend = str(source_manifest.get("codegen_backend") or "triton")
    dflash2 = _dflash2_export_sources(
        dflash2_checkpoint, dflash2_vocab, dst_root, source_manifest, anchor_module, multi_bucket_package,
    )
    is_cpp_bundle = backend == "cpp" and bool(extra_cpp_programs)
    if extra_cpp_programs and backend != "cpp":
        raise ArtifactError("Multi-program serve bundles are only supported for the C++ backend.")

    dst_root.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{dst_root.name}.staging-", dir=dst_root.parent))
    try:
        files = _copy_binary_assets(
            src_root, stage_dir, source_manifest,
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
            _replace_directory_atomically(stage_dir, dst_root)
            return ServeExportResult(
                source_dir=result.source_dir,
                output_dir=dst_root,
                file_count=result.file_count,
                total_bytes=result.total_bytes,
                manifest_bytes=result.manifest_bytes,
                rdata_bytes=result.rdata_bytes,
            )

        # Materialize single flat dense assets/rdata.bin (baking in all assets/sources/!).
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

        # Build minimal manifest.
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
                out_buckets.append(
                    {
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
                    }
                )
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
            add_dflash2_assets(stage_dir, out_manifest, anchor_module.metadata, *dflash2)

        # Write compact JSON atomically (no indentation bloat).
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
        _replace_directory_atomically(stage_dir, dst_root)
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
