# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Record compiler-produced binaries and launch metadata."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.io.file_integrity import write_json_atomic
from flagmega.runtime.backends.triton.precompiled.bundle import PrecompileCaptureSummary
from flagmega.runtime.backends.triton.precompiled.identity import (
    _STATE,
    CUBIN_BLOB_NAME,
    CUBIN_MANIFEST_NAME,
    PRECOMPILED_CUBIN_SCHEMA,
    _artifact_root,
    _extract_direct_abi,
    _kernel_specialization,
    _kernel_symbol,
    _sha256_bytes,
    artifact_semantic_hash_of,
    canonical_function_offset_sha256,
    compute_direct_key,
    cubin_bundle_dir,
)


class PrecompiledCubinRecorder:
    """Capture compiled Triton kernel binaries and direct launch ABIs into 2 files."""

    def __init__(self, artifact: str | Path) -> None:
        self.artifact = _artifact_root(artifact)
        self.bundle_dir = cubin_bundle_dir(self.artifact)
        self.bundle_dir.mkdir(parents=True, exist_ok=True)
        root_manifest_path = self.artifact / "artifact.json"
        self.artifact_semantic_hash = ""
        if root_manifest_path.is_file():
            try:
                root_manifest = json.loads(root_manifest_path.read_text(encoding="utf-8"))
                self.artifact_semantic_hash = artifact_semantic_hash_of(root_manifest)
            except (OSError, ValueError):
                self.artifact_semantic_hash = ""
        self._captured: dict[str, tuple[str, str, bytes, bytes, dict[str, Any]]] = {}
        self._direct_index: dict[str, list[str]] = {}
        self._buckets: dict[str, dict[str, Any]] = {}

    def record_bucket_metadata(
        self,
        manifest: Mapping[str, Any],
        function_offset_specs: Sequence[Mapping[str, Any]],
        kernels: Sequence[Any],
    ) -> None:
        bucket_hash = str(manifest.get("semantic_hash") or "")
        if not bucket_hash:
            return
        bucket_entry = self._buckets.setdefault(
            bucket_hash,
            {
                "launch_contract_sha256": str(manifest.get("launch_contract_sha256") or ""),
                "function_offset_tables_sha256": canonical_function_offset_sha256(function_offset_specs),
                "kernel_arg_names": {},
                "cold_stages": {},
                "stage_grids": {},
                "packed_activations": [],
            },
        )
        arg_names_map: dict[str, list[str]] = bucket_entry["kernel_arg_names"]
        cold_stages: dict[str, list[Any]] = bucket_entry["cold_stages"]
        stage_grids: dict[str, list[int]] = bucket_entry.setdefault("stage_grids", {})
        packed_activations: list[str] = bucket_entry.setdefault("packed_activations", [])

        def register_kernel(k: Any) -> None:
            sym = _kernel_symbol(k)
            names = getattr(k, "arg_names", None)
            if names is not None and sym not in arg_names_map:
                arg_names_map[sym] = [str(n) for n in names]
            sg = getattr(k, "flagmega_stage_grid", None)
            if isinstance(sg, Sequence) and not isinstance(sg, (str, bytes)) and sym not in stage_grids:
                stage_grids[sym] = [int(v) for v in sg]
            if getattr(k, "flagmega_packed_activation", False) and sym not in packed_activations:
                packed_activations.append(sym)
            marker = getattr(k, "flagmega_cold_stage", None)
            if isinstance(marker, tuple) and len(marker) == 5 and sym not in cold_stages:
                phase, layer, experts, s1, s2 = marker
                s1_sym = _kernel_symbol(s1) if s1 is not None else None
                s2_sym = _kernel_symbol(s2) if s2 is not None else None
                cold_stages[sym] = [
                    int(phase),
                    layer if isinstance(layer, str) else int(layer),
                    int(experts),
                    s1_sym,
                    s2_sym,
                ]
                if s1 is not None:
                    register_kernel(s1)
                if s2 is not None:
                    register_kernel(s2)

        for kernel in kernels:
            register_kernel(kernel)

    def record(
        self,
        kernel: Any,
        arguments: Sequence[object],
        launch_options: Mapping[str, object],
        compiled: Any,
    ) -> None:
        spec = _kernel_specialization(kernel, arguments, launch_options)
        if spec is None or compiled is None:
            return
        key, _, backend, symbol, signature, constexprs, attrs = spec
        binary_ext = getattr(backend, "binary_ext", "cubin")
        b_hash = str(getattr(_STATE, "bucket_semantic_hash", ""))
        dkey = compute_direct_key(b_hash, symbol, arguments, launch_options)
        bucket_list = self._direct_index.setdefault(dkey, [])
        if key not in bucket_list:
            bucket_list.append(key)
        if key in self._captured:
            return
        binary_bytes = getattr(compiled, "kernel", None)
        if not isinstance(binary_bytes, (bytes, bytearray)):
            return
        metadata_group = getattr(compiled, "metadata_group", None) or {}
        meta_src = next((Path(p) for name, p in metadata_group.items() if str(name).endswith(".json")), None)
        if meta_src is None or not meta_src.is_file():
            return
        direct_abi = _extract_direct_abi(kernel, signature, constexprs, attrs, binary_ext)
        self._captured[key] = (symbol, binary_ext, bytes(binary_bytes), meta_src.read_bytes(), direct_abi)

    def record_helper(
        self,
        namespace: str,
        symbol: str,
        kernel: Any,
        arguments: Sequence[object],
        launch_options: Mapping[str, object],
        compiled: Any,
    ) -> None:
        previous_bucket = getattr(_STATE, "bucket_semantic_hash", "")
        _STATE.bucket_semantic_hash = str(namespace)
        try:
            spec = _kernel_specialization(kernel, arguments, launch_options)
            if spec is None or compiled is None:
                return
            key, _, backend, _, signature, constexprs, attrs = spec
            binary_ext = getattr(backend, "binary_ext", "cubin")
            dkey = compute_direct_key(namespace, symbol, arguments, launch_options)
            bucket_list = self._direct_index.setdefault(dkey, [])
            if key not in bucket_list:
                bucket_list.append(key)
            if key in self._captured:
                return
            binary_bytes = getattr(compiled, "kernel", None)
            if not isinstance(binary_bytes, (bytes, bytearray)):
                return
            metadata_group = getattr(compiled, "metadata_group", None) or {}
            meta_src = next((Path(p) for name, p in metadata_group.items() if str(name).endswith(".json")), None)
            if meta_src is None or not meta_src.is_file():
                return
            direct_abi = _extract_direct_abi(kernel, signature, constexprs, attrs, binary_ext)
            self._captured[key] = (symbol, binary_ext, bytes(binary_bytes), meta_src.read_bytes(), direct_abi)
        finally:
            _STATE.bucket_semantic_hash = previous_bucket

    def finalize(self) -> PrecompileCaptureSummary:
        blob_path = self.bundle_dir / CUBIN_BLOB_NAME
        entries: dict[str, dict[str, Any]] = {}
        cursor = 0
        blob_hasher = hashlib.sha256()
        all_direct = bool(self._captured) and bool(self._buckets)
        with blob_path.open("wb") as writer:
            for key in sorted(self._captured):
                symbol, binary_ext, bin_bytes, meta_bytes, direct_abi = self._captured[key]
                bin_offset = cursor
                writer.write(bin_bytes)
                blob_hasher.update(bin_bytes)
                cursor += len(bin_bytes)

                meta_offset = cursor
                writer.write(meta_bytes)
                blob_hasher.update(meta_bytes)
                cursor += len(meta_bytes)

                if not direct_abi.get("direct_supported"):
                    all_direct = False
                entries[key] = {
                    "symbol": symbol,
                    "binary_ext": binary_ext,
                    "binary_offset": bin_offset,
                    "binary_nbytes": len(bin_bytes),
                    "binary_sha256": _sha256_bytes(bin_bytes),
                    "metadata_offset": meta_offset,
                    "metadata_nbytes": len(meta_bytes),
                    "metadata_sha256": _sha256_bytes(meta_bytes),
                    **direct_abi,
                }

        payload = {
            "schema": PRECOMPILED_CUBIN_SCHEMA,
            "artifact_semantic_hash": self.artifact_semantic_hash,
            "direct_launch": all_direct,
            "blob": CUBIN_BLOB_NAME,
            "blob_nbytes": cursor,
            "blob_sha256": blob_hasher.hexdigest(),
            "count": len(entries),
            "buckets": self._buckets,
            "direct_index": self._direct_index,
            "entries": entries,
        }
        write_json_atomic(self.bundle_dir / CUBIN_MANIFEST_NAME, payload)
        total_bytes = sum(int(entry["binary_nbytes"]) for entry in entries.values())
        return PrecompileCaptureSummary(self.bundle_dir, len(entries), total_bytes, direct_launch=all_direct)
