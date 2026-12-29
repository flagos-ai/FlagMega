# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lazy safetensors shard discovery and byte-range access."""

from __future__ import annotations

import json
import struct
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from itertools import pairwise
from math import prod
from pathlib import Path
from threading import RLock
from typing import Any

from flagmega.errors import ImporterError
from flagmega.io.file_integrity import FileIdentity, stat_identity
from flagmega.io.storage_types import RawTensorMeta, TensorByteRange, _integrity_digests, _source_digest

_SAFETENSORS_DTYPES = {
    "BOOL": ("bool", 1),
    "U8": ("uint8", 1),
    "I32": ("int32", 4),
    "I64": ("int64", 8),
    "BF16": ("bfloat16", 2),
    "F16": ("float16", 2),
    "F32": ("float32", 4),
    "F8_E4M3": ("float8_e4m3fn", 1),
    "F8_E4M3FN": ("float8_e4m3fn", 1),
}


class SafetensorsStorage:
    """A metadata-first checkpoint reader that never instantiates a model."""

    def __init__(self, root: str | Path, *, integrity_report: str | Path | None = None) -> None:
        path = Path(root).absolute()
        self._single_shard = path.name if path.is_file() and path.suffix == ".safetensors" else None
        self.root = path.parent.resolve() if self._single_shard else path.resolve()
        config_path = self.root / "config.json"
        if not config_path.is_file() and not self._single_shard:
            raise ImporterError(f"Checkpoint config.json is missing under {self.root}.")
        try:
            self._config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
        except (OSError, json.JSONDecodeError) as error:
            raise ImporterError(f"Failed to read checkpoint config {config_path}: {error}") from error
        self._headers: dict[str, dict[str, Any]] = {}
        self._payload_offsets: dict[str, int] = {}
        self._tensor_ranges: dict[str, TensorByteRange] = {}
        self._resolved_shards: dict[str, Path] = {}
        self._weight_map = self._load_weight_map()
        self._source_digests: dict[Path, tuple[FileIdentity, str]] = {}
        self._tensor_handles = OrderedDict()
        self._tensor_handles_lock = RLock()
        if integrity_report is not None:
            self.attach_integrity_report(integrity_report)

    def attach_integrity_report(self, path: str | Path) -> None:
        self._source_digests.update(_integrity_digests(path, self.root, self._resolve_shard))

    @staticmethod
    def _source_identity(stat) -> FileIdentity:
        return stat_identity(stat)

    def verified_source_digest(self, path: str | Path) -> str | None:
        """Return an existing digest proof for this unchanged version, without payload I/O.

        Unknown or changed versions need the ordinary source_file_digest audit.
        Cache admission can require this proof while forbidding payload reads.
        """
        source = Path(path).resolve()
        if source not in set(self._resolved_shards.values()):
            return None
        cached = self._source_digests.get(source)
        if cached is None or cached[0] != self._source_identity(source.stat()):
            return None
        return cached[1]

    def source_file_digest(self, path: str | Path) -> str:
        """Digest one source file once, or reuse an unchanged audited identity."""
        source = Path(path).resolve()
        if source not in set(self._resolved_shards.values()):
            # A host lookup can name an indexed shard by byte range before any
            # tensor in it has been resolved by the checkpoint reader.
            for name in dict.fromkeys(self._weight_map.values()):
                if self._resolve_shard(name, require_exists=False) == source and self._resolve_shard(name) == source:
                    break
            else:
                raise ImporterError(f"Digest source {source} is not a resolved checkpoint shard.")
        return _source_digest(source, self._source_digests)

    @property
    def config(self) -> Mapping[str, Any]:
        return self._config

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._weight_map))

    def raw_tensor_meta(self, key: str) -> RawTensorMeta:
        try:
            source = self._weight_map[key]
        except KeyError as error:
            raise ImporterError(f"Checkpoint tensor {key!r} is missing.") from error
        header = self._header(source)
        try:
            metadata = header[key]
        except KeyError as error:
            raise ImporterError(f"Tensor {key!r} is absent from its indexed shard {source!r}.") from error
        raw_dtype = str(metadata.get("dtype"))
        try:
            dtype, _ = _SAFETENSORS_DTYPES[raw_dtype]
        except KeyError as error:
            raise ImporterError(f"Tensor {key!r} uses unsupported safetensors dtype {raw_dtype!r}.") from error
        shape = tuple(int(value) for value in metadata.get("shape", ()))
        offsets = metadata.get("data_offsets")
        return RawTensorMeta(
            key,
            dtype,
            shape,
            source,
            None if offsets is None else (int(offsets[0]), int(offsets[1])),
        )

    def load_tensor(self, key: str, *, device: str = "cpu"):
        info = self.raw_tensor_meta(key)
        try:
            from safetensors import safe_open
        except ImportError as error:
            raise ImporterError("Loading checkpoint values requires the optional 'safetensors' package.") from error
        path = self._resolve_shard(info.source)
        # Each returned tensor retains its source storage. Opening one file
        # per tensor therefore retains one whole-shard mapping per weight,
        # exhausting the process's mapping budget on large expert banks.
        # Share a bounded set of readers; returned tensor views keep their
        # storage alive independently when a reader is evicted.
        cache_key = (path, str(device))
        with self._tensor_handles_lock:
            identity = self._source_identity(path.stat())
            cached = self._tensor_handles.pop(cache_key, None)
            if cached is not None and cached[0] != identity:
                cached[1].__exit__(None, None, None)
                cached = None
            if cached is None:
                handle = safe_open(path, framework="pt", device=device)
                handle.__enter__()
                cached = (identity, handle)
            self._tensor_handles[cache_key] = cached
            if len(self._tensor_handles) > 128:
                _, (_, evicted) = self._tensor_handles.popitem(last=False)
                evicted.__exit__(None, None, None)
            handle = cached[1]
            return handle.get_tensor(key)

    def tensor_byte_range(self, key: str) -> TensorByteRange:
        """Return the already-validated raw safetensors payload range."""

        cached = self._tensor_ranges.get(key)
        if cached is not None:
            return cached
        info = self.raw_tensor_meta(key)
        if info.data_offsets is None:  # pragma: no cover - safetensors requires it.
            raise ImporterError(f"Tensor {key!r} has no safetensors data offsets.")
        path = self._resolve_shard(info.source)
        payload_offset = self._payload_offsets.get(info.source)
        if payload_offset is None:
            # ``raw_tensor_meta`` has already parsed and validated the complete
            # header. Reading its fixed prefix again avoids retaining a second
            # model-sized metadata structure solely for one scalar offset.
            try:
                with path.open("rb") as stream:
                    prefix = stream.read(8)
                if len(prefix) != 8:
                    raise ImporterError(
                        f"Safetensors shard {path} is shorter than its header prefix."
                    )
                payload_offset = 8 + struct.unpack("<Q", prefix)[0]
            except ImporterError:
                raise
            except (OSError, struct.error) as error:
                raise ImporterError(
                    f"Failed to locate safetensors payload in {path}: {error}"
                ) from error
            self._payload_offsets[info.source] = payload_offset
        start, end = info.data_offsets
        result = TensorByteRange._from_resolved_shard(path, payload_offset + start, end - start)
        self._tensor_ranges[key] = result
        return result

    def cache_identity(self, keys: Iterable[str]) -> Mapping[str, Any]:
        """Return a cheap identity for build-cache invalidation.

        The identity deliberately includes both the validated tensor metadata
        and the backing shard's file identity. Replacing or editing a shard
        therefore invalidates cached materializations without reading all
        model payload bytes on every compiler iteration.
        """

        tensors = []
        sources: dict[str, dict[str, object]] = {}
        for key in sorted(set(str(value) for value in keys)):
            info = self.raw_tensor_meta(key)
            if info.source not in sources:
                path = self._resolve_shard(info.source)
                stat = path.stat()
                sources[info.source] = {
                    "source": info.source,
                    "path": str(path),
                    "device": stat.st_dev,
                    "inode": stat.st_ino,
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            tensors.append({
                "key": info.key,
                "dtype": info.dtype_name,
                "shape": list(info.shape),
                "source": info.source,
                "data_offsets": (
                    None
                    if info.data_offsets is None
                    else list(info.data_offsets)
                ),
            })
        return {
            "schema": "flagmega.directory-checkpoint-cache-identity/v1",
            "tensors": tensors,
            "sources": [sources[key] for key in sorted(sources)],
        }

    def _load_weight_map(self) -> dict[str, str]:
        index_candidates = [] if self._single_shard else sorted(self.root.glob("*.safetensors.index.json"))
        if index_candidates:
            if len(index_candidates) != 1:
                raise ImporterError(
                    f"Checkpoint {self.root} contains multiple safetensors indices: "
                    f"{[value.name for value in index_candidates]}.")
            try:
                data = json.loads(index_candidates[0].read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ImporterError(
                    f"Failed to read safetensors index {index_candidates[0]}: {error}"
                ) from error
            weight_map = data.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ImporterError(f"Safetensors index {index_candidates[0]} has no non-empty weight_map.")
            result = {}
            validated_sources = set()
            for key, value in weight_map.items():
                tensor_key = str(key)
                source = str(value)
                if not tensor_key or tensor_key == "__metadata__":
                    raise ImporterError(
                        f"Safetensors index {index_candidates[0]} contains invalid tensor key {tensor_key!r}."
                    )
                if source not in validated_sources:
                    self._resolve_shard(source, require_exists=False)
                    validated_sources.add(source)
                result[tensor_key] = source
            return result

        shards = ([self.root / self._single_shard] if self._single_shard
                  else sorted(self.root.glob("*.safetensors")))
        if not shards:
            raise ImporterError(f"Checkpoint {self.root} has no .safetensors files or index.")
        weight_map: dict[str, str] = {}
        for shard in shards:
            # ``glob`` follows the directory entry but does not establish that
            # a symlink target belongs to this checkpoint.  Route unindexed
            # shards through the same resolver as indexed shards.
            path = self._resolve_shard(shard.name)
            header = _read_safetensors_header(path)
            for key in header:
                if key == "__metadata__":
                    continue
                if key in weight_map:
                    raise ImporterError(f"Tensor {key!r} appears in both {weight_map[key]!r} and {shard.name!r}.")
                weight_map[key] = shard.name
            self._headers[shard.name] = header
        return weight_map

    def _header(self, source: str) -> dict[str, Any]:
        if source not in self._headers:
            path = self._resolve_shard(source)
            self._headers[source] = _read_safetensors_header(path)
        return self._headers[source]

    def _resolve_shard(self, source: str, *, require_exists: bool = True) -> Path:
        if require_exists and source in self._resolved_shards:
            return self._resolved_shards[source]
        candidate = Path(source)
        if (
            not source
            or candidate.is_absolute()
            or candidate.suffix != ".safetensors"
            or any(part in {"", ".", ".."} for part in candidate.parts)
        ):
            raise ImporterError(
                f"Checkpoint shard path {source!r} must be a safe relative .safetensors path."
            )
        path = (self.root / candidate).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as error:
            if not self._is_huggingface_blob(path):
                raise ImporterError(
                    f"Checkpoint shard path {source!r} escapes root {self.root}."
                ) from error
        if require_exists and not path.is_file():
            raise ImporterError(
                f"Checkpoint shard {source!r} does not exist under {self.root}."
            )
        if require_exists:
            # Retain the canonical path, including an accepted HF blob target.
            # A later symlink change cannot redirect a cached reader outside
            # the validated tree. cache_identity still stats this backing file.
            self._resolved_shards[source] = path
        return path

    def _is_huggingface_blob(self, path: Path) -> bool:
        """Accept the canonical HF snapshot-to-blob symlink, and only it.

        Hugging Face stores immutable objects at
        ``models--ORG--NAME/blobs`` and exposes a revision through symlinks in
        ``snapshots/REV``.  A generic escaping symlink remains rejected.
        """

        snapshots = self.root.parent
        model_root = snapshots.parent
        if snapshots.name != "snapshots" or not model_root.name.startswith("models--"):
            return False
        blob_root = (model_root / "blobs").resolve()
        try:
            relative = path.relative_to(blob_root)
        except ValueError:
            return False
        return bool(relative.parts) and all(part not in {"", ".", ".."} for part in relative.parts)


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    try:
        file_bytes = path.stat().st_size
        with path.open("rb") as stream:
            length_bytes = stream.read(8)
            if len(length_bytes) != 8:
                raise ImporterError(f"Safetensors shard {path} is shorter than its header prefix.")
            header_length = struct.unpack("<Q", length_bytes)[0]
            if header_length <= 0 or header_length > 256 * 1024 * 1024:
                raise ImporterError(f"Safetensors shard {path} has invalid header length {header_length}.")
            payload = stream.read(header_length)
            if len(payload) != header_length:
                raise ImporterError(f"Safetensors shard {path} has a truncated header.")
        header = json.loads(payload)
    except ImporterError:
        raise
    except (OSError, json.JSONDecodeError, struct.error) as error:
        raise ImporterError(f"Failed to read safetensors header {path}: {error}") from error
    if not isinstance(header, dict):
        raise ImporterError(f"Safetensors header {path} must be a JSON object.")
    data_bytes = file_bytes - 8 - header_length
    intervals = []
    for key, metadata in header.items():
        if key == "__metadata__":
            if not isinstance(metadata, dict):
                raise ImporterError(f"Safetensors __metadata__ in {path} must be an object.")
            continue
        if not isinstance(key, str) or not key or not isinstance(metadata, dict):
            raise ImporterError(f"Safetensors header {path} contains an invalid tensor entry.")
        raw_dtype = metadata.get("dtype")
        shape = metadata.get("shape")
        offsets = metadata.get("data_offsets")
        if raw_dtype not in _SAFETENSORS_DTYPES:
            raise ImporterError(
                f"Tensor {key!r} uses unsupported safetensors dtype {raw_dtype!r}."
            )
        if not isinstance(shape, list) or any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in shape
        ):
            raise ImporterError(f"Tensor {key!r} has invalid safetensors shape {shape!r}.")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(value, int) or isinstance(value, bool) for value in offsets)
            or not 0 <= offsets[0] <= offsets[1] <= data_bytes
        ):
            raise ImporterError(f"Tensor {key!r} has invalid safetensors offsets {offsets!r}.")
        expected = prod(shape, start=1) * _SAFETENSORS_DTYPES[raw_dtype][1]
        if offsets[1] - offsets[0] != expected:
            raise ImporterError(
                f"Tensor {key!r} byte range has size {offsets[1] - offsets[0]}, expected {expected}."
            )
        intervals.append((offsets[0], offsets[1], key))
    intervals.sort()
    for lhs, rhs in pairwise(intervals):
        if lhs[1] > rhs[0]:
            raise ImporterError(
                f"Safetensors tensors {lhs[2]!r} and {rhs[2]!r} overlap in {path}."
            )
    return header
