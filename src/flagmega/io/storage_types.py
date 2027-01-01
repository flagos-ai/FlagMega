# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint metadata, byte ranges, and the in-memory storage adapter."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from flagmega.errors import ImporterError
from flagmega.io.file_integrity import hash_file, stat_identity


@dataclass(frozen=True)
class RawTensorMeta:
    """Physical checkpoint metadata with a canonical scalar dtype name."""

    key: str
    dtype_name: str
    shape: tuple[int, ...]
    source: str
    data_offsets: tuple[int, int] | None = None
    quant_type: str | None = None
    physical_shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))
        if self.physical_shape is not None:
            object.__setattr__(self, "physical_shape", tuple(self.physical_shape))
        if not self.key or not self.source:
            raise ImporterError("RawTensorMeta requires non-empty key and source.")
        if not isinstance(self.dtype_name, str) or not self.dtype_name:
            raise ImporterError(f"Tensor {self.key!r} has an invalid dtype descriptor.")
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in self.shape):
            raise ImporterError(f"Tensor {self.key!r} has invalid shape {self.shape!r}.")
        if self.data_offsets is not None:
            object.__setattr__(self, "data_offsets", tuple(self.data_offsets))
            if (len(self.data_offsets) != 2
                    or any(not isinstance(value, int) or isinstance(value, bool) for value in self.data_offsets)
                    or not 0 <= self.data_offsets[0] <= self.data_offsets[1]):
                raise ImporterError(f"Tensor {self.key!r} has invalid data offsets {self.data_offsets!r}.")
        if self.quant_type is not None and not str(self.quant_type):
            raise ImporterError(f"Tensor {self.key!r} has an empty quantization type.")
        if self.physical_shape is not None and any(not isinstance(value, int) or isinstance(value, bool) or value < 0
                                                   for value in self.physical_shape):
            raise ImporterError(f"Tensor {self.key!r} has invalid physical shape {self.physical_shape!r}.")


@dataclass(frozen=True)
class TensorByteRange:
    """Verified contiguous tensor payload inside a local checkpoint shard.

    Artifact packing can copy representation-preserving constant recipes from
    this range without importing PyTorch or constructing a model-sized tensor.
    The range is an optional checkpoint capability; semantic transforms still
    use ``load_tensor``.
    """

    path: Path
    offset: int
    nbytes: int
    quant_type: str | None = None
    invert_scale2: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path).resolve())
        self._validate_limits()

    def _validate_limits(self) -> None:
        if (
            isinstance(self.offset, bool)
            or not isinstance(self.offset, int)
            or self.offset < 0
            or isinstance(self.nbytes, bool)
            or not isinstance(self.nbytes, int)
            or self.nbytes < 0
        ):
            raise ImporterError("TensorByteRange offset/nbytes must be non-negative integers.")

    def read_bytes(self) -> bytes:
        """Read precisely the declared range."""
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            data = stream.read(self.nbytes)
        if len(data) != self.nbytes:
            raise ImporterError(f"Short tensor byte range read from {self.path}.")
        return data

    @classmethod
    def _from_resolved_shard(cls, path: Path, offset: int, nbytes: int):
        """Use SafetensorsStorage's already canonical, verified shard path.

        Shard resolution enforces containment/existence and pins one path for
        the checkpoint handle. Every tensor still checks its range limits;
        re-resolving that same file per tensor adds no new validation.
        """
        result = object.__new__(cls)
        object.__setattr__(result, "path", path)
        object.__setattr__(result, "offset", offset)
        object.__setattr__(result, "nbytes", nbytes)
        result._validate_limits()
        return result


class CheckpointStorage(Protocol):
    """Physical reads shared by importers, evaluators and artifact writers."""

    @property
    def config(self) -> Mapping[str, object]: ...

    @property
    def keys(self) -> Iterable[str]: ...

    def raw_tensor_meta(self, key: str) -> RawTensorMeta: ...

    @property
    def alignment(self) -> int:
        return int(self._reader.alignment)

    def metadata(self, key: str, default: Any = None) -> Any:
        return self._metadata(key, default)

    def raw_tensor_range(self, key: str) -> TensorByteRange:
        """Return the raw GGUF file byte range for any stored tensor (quantized or scalar)."""
        raw = self._aliases.get(key, key)
        tensor = self._raw.get(raw)
        if tensor is None:
            raise ImporterError(f"GGUF tensor {key!r} is missing.")
        raw_type = str(tensor.tensor_type.name)
        quant_type = raw_type if raw_type in self._QUANTIZED else None
        return TensorByteRange(self._tensor_files[raw], int(tensor.data_offset), int(tensor.n_bytes), quant_type)

    def read_raw_bytes(self, key: str, offset: int, nbytes: int) -> bytes:
        """Read ``nbytes`` starting at ``offset`` bytes inside raw GGUF tensor ``key``."""
        span = self.raw_tensor_range(key)
        reader = self._readers[span.path]
        start = span.offset + offset
        return bytes(reader.data[start:start + nbytes])

    def tensor_byte_range(self, key: str) -> TensorByteRange | None: ...

    def load_tensor(self, key: str, *, device: str = "cpu") -> Any: ...

    def source_file_digest(self, path: str | Path) -> str: ...

    def cache_identity(self, keys: Iterable[str]) -> Mapping[str, object] | None: ...


def _source_digest(source, cache):
    before = stat_identity(source.stat())
    cached = cache.get(source)
    if cached is not None and cached[0] == before:
        return cached[1]
    value = hash_file(source)
    if stat_identity(source.stat()) != before:
        raise ImporterError(f"Checkpoint source {source} changed during its digest.")
    cache[source] = (before, value)
    return value


def _integrity_digests(path, checkpoint, resolve_source):
    """Reuse local SHA-256 audit evidence only for unchanged source files."""
    report_path = Path(path)
    report = json.loads(report_path.read_text())
    if (report.get("ok") is not True or Path(report.get("checkpoint", "")).resolve() != checkpoint
            or not isinstance(report.get("shards"), list)):
        raise ImporterError("Checkpoint integrity report does not describe this verified input.")
    audited_at = report_path.stat().st_mtime_ns
    bound = {}
    for record in report["shards"]:
        source = resolve_source(str(record.get("file", "")))
        stat = source.stat()
        digest = record.get("sha256")
        if (source in bound or record.get("ok") is not True or record.get("size") != stat.st_size
                or not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)
                or record.get("expected_sha256", digest) != digest
                or max(stat.st_mtime_ns, stat.st_ctime_ns) > audited_at):
            raise ImporterError(f"Checkpoint integrity report is stale or invalid for {source}.")
        bound[source] = (stat_identity(stat), digest)
    return bound


class DictStorage:
    """Metadata/tensor checkpoint used by tests and programmatic importers."""

    def __init__(
        self,
        config: Mapping[str, Any],
        tensors: Mapping[str, RawTensorMeta],
        values: Mapping[str, Any] | None = None,
    ) -> None:
        self._config = dict(config)
        self._tensors = dict(tensors)
        self._values = dict(values or {})

    @property
    def config(self) -> Mapping[str, Any]:
        return self._config

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._tensors))

    def raw_tensor_meta(self, key: str) -> RawTensorMeta:
        try:
            return self._tensors[key]
        except KeyError as error:
            raise ImporterError(f"Checkpoint tensor {key!r} is missing.") from error

    def load_tensor(self, key: str, *, device: str = "cpu"):
        try:
            value = self._values[key]
        except KeyError as error:
            raise ImporterError(f"Memory checkpoint has no tensor value for {key!r}.") from error
        return value.to(device=device) if hasattr(value, "to") else value

    def tensor_byte_range(self, key: str) -> None:
        # In-memory values have no stable external byte range. Artifact writers
        # deliberately fall back to the ordinary tensor evaluator.
        self.raw_tensor_meta(key)
        return None

    def source_file_digest(self, path: str | Path) -> str:
        raise ImporterError(f"Memory checkpoint has no source file {path}.")

    def cache_identity(self, keys: Iterable[str]) -> None:
        # Mutable in-memory tensor objects do not have a stable cheap identity.
        for key in keys:
            self.raw_tensor_meta(str(key))
        return None
