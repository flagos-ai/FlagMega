# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read and load verified precompiled device binaries via DeviceHal."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.errors import ArtifactError
from flagmega.runtime.backends.triton.precompiled.identity import (
    _STATE,
    CUBIN_MANIFEST_NAME,
    HELPER_BUCKET_NAMESPACE,
    PRECOMPILED_CUBIN_SCHEMA,
    DirectCubinKernelProxy,
    _direct_preconditions_met,
    _kernel_symbol,
    _resolve_device_index,
    _sha256_bytes,
    active_cubin_recorder,
    compute_direct_key,
    cubin_bundle_dir,
)
from flagmega.runtime.hal import active_device_hal, device_namespace, stream_handle


class PrecompiledCubinBundle:
    """Read-only verified packed device binary bundle attached to an artifact directory."""

    def __init__(
        self,
        bundle_dir: Path,
        entries: Mapping[str, Mapping[str, Any]],
        *,
        blob_path: Path | None = None,
        artifact_semantic_hash: str = "",
        direct_launch: bool = False,
        buckets: Mapping[str, Mapping[str, Any]] | None = None,
        direct_index: Mapping[str, Sequence[str]] | None = None,
        cuda_driver: Any | None = None,
    ) -> None:
        self.bundle_dir = bundle_dir
        self.entries = dict(entries)
        self.blob_path = blob_path
        self.artifact_semantic_hash = str(artifact_semantic_hash)
        self.direct_launch = bool(direct_launch)
        self.buckets = {str(k): dict(v) for k, v in (buckets or {}).items()}
        self.direct_index = {str(k): tuple(v) for k, v in (direct_index or {}).items()}
        self._cuda_driver = cuda_driver
        self._blob_handle = blob_path.open("rb") if blob_path is not None and blob_path.is_file() else None
        self.hits = 0
        self.misses = 0
        self._direct_sessions: dict[tuple[str, int], tuple[Any, Any]] = {}

    def close(self) -> None:
        if self._blob_handle is not None:
            self._blob_handle.close()
            self._blob_handle = None
        self._direct_sessions.clear()

    @classmethod
    def load_if_present(
        cls,
        artifact: str | Path | None,
        *,
        cuda_driver: Any | None = None,
    ) -> PrecompiledCubinBundle | None:
        if artifact is None:
            return None
        bundle_dir = cubin_bundle_dir(artifact)
        manifest_path = bundle_dir / CUBIN_MANIFEST_NAME
        if not manifest_path.is_file():
            return None
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ArtifactError(f"Cannot read precompiled cubin manifest {manifest_path}: {error}") from error
        if not isinstance(payload, Mapping) or payload.get("schema") != PRECOMPILED_CUBIN_SCHEMA:
            raise ArtifactError(f"Unsupported precompiled cubin manifest schema in {manifest_path}.")
        entries = payload.get("entries")
        if not isinstance(entries, Mapping):
            raise ArtifactError(f"Malformed entries in precompiled cubin manifest {manifest_path}.")
        blob_name = payload.get("blob")
        blob_path = None
        if isinstance(blob_name, str) and blob_name:
            blob_path = resolve_artifact_path(bundle_dir, blob_name)
            if not blob_path.is_file():
                raise ArtifactError(f"Missing precompiled cubin blob {blob_path}.")
        buckets = payload.get("buckets")
        direct_index = payload.get("direct_index")
        return cls(
            bundle_dir,
            entries,
            blob_path=blob_path,
            artifact_semantic_hash=str(payload.get("artifact_semantic_hash") or ""),
            direct_launch=bool(payload.get("direct_launch", False)),
            buckets=buckets if isinstance(buckets, Mapping) else None,
            direct_index=direct_index if isinstance(direct_index, Mapping) else None,
            cuda_driver=cuda_driver,
        )

    @classmethod
    def try_build_direct_proxies(
        cls,
        artifact: str | Path,
        root_semantic_hash: str,
        bucket_manifest: Mapping[str, Any],
    ) -> DirectCubinKernelProxy | tuple[DirectCubinKernelProxy, ...] | None:
        """Return verified Triton-free kernel proxies if direct binary launch covers this bucket."""
        if active_cubin_recorder() is not None:
            return None
        if os.environ.get("FLAGMEGA_DISABLE_DIRECT_CUBIN") == "1":
            return None
        bundle = cls.load_if_present(artifact)
        if bundle is None:
            return None
        try:
            if not bundle.direct_launch:
                return None
            if bundle.artifact_semantic_hash != str(root_semantic_hash):
                return None
            bucket_hash = str(bucket_manifest.get("semantic_hash") or "")
            bucket_meta = bundle.buckets.get(bucket_hash)
            if not isinstance(bucket_meta, Mapping):
                return None
            expected_lc = str(bucket_manifest.get("launch_contract_sha256") or "")
            recorded_lc = str(bucket_meta.get("launch_contract_sha256") or "")
            if expected_lc and recorded_lc and expected_lc != recorded_lc:
                raise ArtifactError(
                    "Precompiled cubin manifest launch_contract_sha256 does not match the artifact."
                )
            arg_names_map = bucket_meta.get("kernel_arg_names") or {}
            cold_stages = bucket_meta.get("cold_stages") or {}
            stage_grids = bucket_meta.get("stage_grids") or {}
            packed_activations = set(bucket_meta.get("packed_activations") or ())
            fn_offset_sha = str(bucket_meta.get("function_offset_tables_sha256") or "")
            codegen = bucket_manifest.get("codegen") or {}
            raw_kernels = codegen.get("kernels")

            proxies_by_entry: dict[str, DirectCubinKernelProxy] = {}

            def get_proxy(entry_sym: str) -> DirectCubinKernelProxy:
                proxy = proxies_by_entry.get(entry_sym)
                if proxy is None:
                    proxy = DirectCubinKernelProxy(
                        entry_sym,
                        bucket_semantic_hash=bucket_hash,
                        arg_names=arg_names_map.get(entry_sym, ()),
                        launch_contract_sha256=recorded_lc,
                        function_offset_tables_sha256=fn_offset_sha,
                    )
                    proxies_by_entry[entry_sym] = proxy
                    sg = stage_grids.get(entry_sym)
                    if isinstance(sg, Sequence) and not isinstance(sg, (str, bytes)):
                        proxy.flagmega_stage_grid = tuple(int(v) for v in sg)
                    if entry_sym in packed_activations:
                        proxy.flagmega_packed_activation = True
                    cs = cold_stages.get(entry_sym)
                    if isinstance(cs, Sequence) and len(cs) == 5:
                        phase, layer, experts, s1, s2 = cs
                        proxy.flagmega_cold_stage = (
                            int(phase),
                            layer if isinstance(layer, str) else int(layer),
                            int(experts),
                            get_proxy(str(s1)) if s1 is not None else None,
                            get_proxy(str(s2)) if s2 is not None else None,
                        )
                return proxy

            if raw_kernels is None:
                symbol = str(codegen.get("symbol") or "")
                return get_proxy(symbol)
            return tuple(
                get_proxy(str(spec.get("entry_symbol") or spec["symbol"]))
                for spec in raw_kernels
            )
        finally:
            bundle.close()

    def _read_entry_bytes(self, symbol: str, key: str, entry: Mapping[str, Any]) -> tuple[bytes, bytes]:
        bin_sha = str(entry.get("binary_sha256", ""))
        meta_sha = str(entry.get("metadata_sha256", ""))
        if self._blob_handle is not None and "binary_offset" in entry:
            self._blob_handle.seek(int(entry["binary_offset"]))
            bin_bytes = self._blob_handle.read(int(entry["binary_nbytes"]))
            self._blob_handle.seek(int(entry["metadata_offset"]))
            meta_bytes = self._blob_handle.read(int(entry["metadata_nbytes"]))
        else:
            bin_path = resolve_artifact_path(self.bundle_dir, str(entry.get("binary", "")))
            meta_path = resolve_artifact_path(self.bundle_dir, str(entry.get("metadata", "")))
            if not bin_path.is_file() or not meta_path.is_file():
                raise ArtifactError(f"Missing precompiled kernel binary or metadata for {symbol!r} ({key[:12]}).")
            bin_bytes = bin_path.read_bytes()
            meta_bytes = meta_path.read_bytes()
        if _sha256_bytes(bin_bytes) != bin_sha:
            raise ArtifactError(f"Precompiled kernel binary digest mismatch for {symbol!r} ({key[:12]}).")
        if _sha256_bytes(meta_bytes) != meta_sha:
            raise ArtifactError(f"Precompiled kernel metadata digest mismatch for {symbol!r} ({key[:12]}).")
        return bin_bytes, meta_bytes

    def load_direct_compiled(
        self,
        kernel: Any,
        arguments: Sequence[object],
        launch_options: Mapping[str, object],
        *,
        bucket_semantic_hash: str = "",
        device: object = None,
    ) -> Any | None:
        """Load a precompiled binary directly through the active DeviceHal without importing Triton."""
        if not self.direct_launch or not self.direct_index:
            return None
        if os.environ.get("FLAGMEGA_DISABLE_DIRECT_CUBIN") == "1":
            return None
        symbol = _kernel_symbol(kernel)
        b_hash = str(bucket_semantic_hash or getattr(kernel, "bucket_semantic_hash", ""))
        dkey = compute_direct_key(b_hash, symbol, arguments, launch_options)
        candidates = self.direct_index.get(dkey, ())
        hal = active_device_hal(device)
        for entry_key in candidates:
            entry = self.entries.get(entry_key)
            if not isinstance(entry, Mapping) or not entry.get("direct_supported"):
                continue
            if not _direct_preconditions_met(entry, arguments, device=device):
                continue
            bin_bytes, meta_bytes = self._read_entry_bytes(symbol, entry_key, entry)
            try:
                metadata = json.loads(meta_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as error:
                raise ArtifactError(
                    f"Malformed precompiled kernel metadata for {symbol!r} ({entry_key[:12]}): {error}"
                ) from error
            params = [(int(idx), str(ty)) for idx, ty in entry.get("params", ())]
            pointer_alignments = {int(k): int(v) for k, v in entry.get("pointer_alignments", {}).items()}
            compiled = hal.load_direct_binary_kernel(
                binary_bytes=bin_bytes,
                binary_sha256=str(entry["binary_sha256"]),
                metadata=metadata,
                params=params,
                pointer_alignments=pointer_alignments,
                device_index=_resolve_device_index(device),
                driver=self._cuda_driver,
            )
            if compiled is not None:
                self.hits += 1
                return compiled
        return None

    def launch_direct_helper(
        self,
        symbol: str,
        grid: tuple[int, ...],
        arguments: Sequence[object],
        launch_options: Mapping[str, object],
        *,
        namespace: str = HELPER_BUCKET_NAMESPACE,
        device: object = None,
    ) -> bool:
        """Launch a precompiled helper kernel directly through the active DeviceHal without importing Triton."""
        if not self.direct_launch or not self.direct_index:
            return False
        if os.environ.get("FLAGMEGA_DISABLE_DIRECT_CUBIN") == "1":
            return False
        dkey = compute_direct_key(namespace, symbol, arguments, launch_options)
        candidates = self.direct_index.get(dkey, ())
        if not candidates:
            return False
        device_idx = _resolve_device_index(device)
        hal = active_device_hal(device)
        for entry_key in candidates:
            entry = self.entries.get(entry_key)
            if not isinstance(entry, Mapping) or not entry.get("direct_supported"):
                continue
            if not _direct_preconditions_met(entry, arguments, device=device):
                continue
            cache_key = (entry_key, device_idx)
            cached = self._direct_sessions.get(cache_key)
            if cached is None:
                bin_bytes, meta_bytes = self._read_entry_bytes(symbol, entry_key, entry)
                try:
                    metadata = json.loads(meta_bytes.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as error:
                    raise ArtifactError(
                        f"Malformed precompiled kernel metadata for {symbol!r} ({entry_key[:12]}): {error}"
                    ) from error
                params = [(int(idx), str(ty)) for idx, ty in entry.get("params", ())]
                pointer_alignments = {int(k): int(v) for k, v in entry.get("pointer_alignments", {}).items()}
                compiled = hal.load_direct_binary_kernel(
                    binary_bytes=bin_bytes,
                    binary_sha256=str(entry["binary_sha256"]),
                    metadata=metadata,
                    params=params,
                    pointer_alignments=pointer_alignments,
                    device_index=device_idx,
                    driver=self._cuda_driver,
                )
                if compiled is None:
                    continue
                scratch = None
                scratch_size = int(getattr(compiled.metadata, "global_scratch_size", 0) or 0)
                if scratch_size > 0:
                    import torch

                    scratch = SimpleNamespace(
                        buffer=torch.empty(scratch_size, dtype=torch.uint8, device=f"{hal.device_type}:{device_idx}")
                    )
                session = compiled.bind_session(
                    arguments, tuple(range(len(arguments))), scratch,
                )
                cached = (session, scratch)
                self._direct_sessions[cache_key] = cached
            session, _ = cached
            import torch

            ns = device_namespace(torch, device)
            stream_ptr = 0 if ns is None else stream_handle(ns.current_stream(device_idx))
            gx = int(grid[0]) if len(grid) >= 1 else 1
            gy = int(grid[1]) if len(grid) >= 2 else 1
            gz = int(grid[2]) if len(grid) >= 3 else 1
            session.launch(arguments, (gx, gy, gz), stream_ptr)
            self.hits += 1
            return True
        return False

    def load_compiled(
        self,
        kernel: Any,
        arguments: Sequence[object],
        launch_options: Mapping[str, object],
        *,
        device: object = None,
    ) -> Any | None:
        b_hash = str(getattr(_STATE, "bucket_semantic_hash", "") or getattr(kernel, "bucket_semantic_hash", ""))
        direct = self.load_direct_compiled(
            kernel, arguments, launch_options, bucket_semantic_hash=b_hash, device=device,
        )
        if direct is not None:
            return direct
        self.misses += 1
        return None


@dataclass(frozen=True)
class PrecompileCaptureSummary:
    bundle_dir: Path
    captured_count: int
    total_binary_bytes: int
    direct_launch: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_dir": str(self.bundle_dir),
            "captured_count": self.captured_count,
            "total_binary_bytes": self.total_binary_bytes,
            "direct_launch": self.direct_launch,
        }
