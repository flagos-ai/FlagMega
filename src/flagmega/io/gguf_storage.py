# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lazy access to sharded GGUF storage and tensor ranges."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from flagmega.errors import ImporterError
from flagmega.io.file_integrity import FileIdentity
from flagmega.io.storage_types import RawTensorMeta, TensorByteRange, _integrity_digests, _source_digest


class GgufStorage:
    """Metadata-first GGUF checkpoint with packed quantized tensor ranges.

    ``gguf`` is an optional dependency because ordinary FlagMega users only
    need safetensors.  The package's ``GGUFReader`` uses a read-only memmap;
    quantized tensor values are never copied or dequantized by this class.
    """

    # GGUF already packs its readonly weights from native byte ranges.
    supports_source_layout = False
    _SPLIT_NAME = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf")
    _QUANT_SUFFIX = re.compile(r"-(?:[IT]?Q[0-9]+(?:_[A-Z0-9]+)*|(?:BF|F|MXFP|NVFP)[0-9]+)$", re.IGNORECASE)
    _QUANTIZED = frozenset({
        "Q4_0",
        "Q4_1",
        "Q5_0",
        "Q5_1",
        "Q8_0",
        "Q8_1",
        "Q2_K",
        "Q3_K",
        "Q3_K_S",
        "Q3_K_M",
        "Q3_K_L",
        "Q4_K",
        "Q4_K_S",
        "Q4_K_M",
        "Q5_K",
        "Q5_K_S",
        "Q5_K_M",
        "Q6_K",
        "Q8_K",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ3_XXS",
        "IQ1_S",
        "IQ4_NL",
        "IQ3_S",
        "IQ2_S",
        "IQ4_XS",
        "IQ1_M",
        "TQ1_0",
        "TQ2_0",
        "MXFP4",
        "NVFP4",
        "Q1_0",
    })

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        if not self.path.is_file() or self.path.suffix.lower() != ".gguf":
            raise ImporterError(f"GGUF checkpoint must be an existing .gguf file: {self.path}")
        match = self._SPLIT_NAME.fullmatch(self.path.name)
        if match:
            stem, ordinal, count = match.groups()
            files = tuple(self.path.with_name(f"{stem}-{i:05d}-of-{count}.gguf")
                          for i in range(1, int(count) + 1))
            if not 1 <= int(ordinal) <= len(files):
                raise ImporterError(f"Invalid GGUF split filename: {self.path}.")
            self.path = files[0]
        else:
            stem, files = self.path.stem, (self.path,)
        self._reader = self._read_shard(self.path)
        self._readers = {self.path: self._reader}
        self._source_digests: dict[Path, tuple[FileIdentity, str]] = {}
        self._raw = {}
        self._tensor_files = {}
        arch = self._metadata("general.architecture")

        def add(file, reader):
            for tensor in reader.tensors:
                if tensor.name in self._raw:
                    raise ImporterError(f"Duplicate GGUF tensor {tensor.name!r} in {file}.")
                self._raw[tensor.name] = tensor
                self._tensor_files[tensor.name] = file

        if self._metadata("split.count", 1) != len(files):
            raise ImporterError(f"GGUF split.count does not match the shard filenames: {self.path}.")
        for index, file in enumerate(files):
            reader = self._reader if index == 0 else self._read_shard(file)
            self._readers[file] = reader
            if match and (self._reader_metadata(reader, "split.no") != index
                          or self._reader_metadata(reader, "split.count") != len(files)):
                raise ImporterError(f"Invalid GGUF split metadata at {file}; expected split.no={index}.")
            add(file, reader)
        backbone_count = len(self._raw)
        count = self._metadata("split.tensors.count")
        sidecar = self._ple_sidecar(arch, stem)
        if sidecar is not None:
            reader = self._read_shard(sidecar)
            if [tensor.name for tensor in reader.tensors] != ["per_layer_token_embd.weight"]:
                raise ImporterError(f"GGUF PLE sidecar must contain only the token embedding table: {sidecar}.")
            self._readers[sidecar] = reader
            add(sidecar, reader)
        self._digest_sources = frozenset(file.resolve() for file in self._readers)
        if count is not None and count not in {backbone_count, len(self._raw)}:
            raise ImporterError(f"GGUF split tensor count is {backbone_count}, expected {count}: {self.path}.")
        if not self._raw:
            raise ImporterError(f"GGUF checkpoint {self.path} contains no tensors.")
        self._initialize_tensor_views(arch)

    @staticmethod
    def _read_shard(file):
        try:
            from gguf import GGUFEndian, GGUFReader
        except ImportError as error:
            raise ImporterError("GGUF checkpoints require the optional 'gguf' package; "
                                "install it with `python -m pip install gguf`.") from error
        try:
            reader = GGUFReader(file)
        except Exception as error:
            raise ImporterError(f"Failed to read GGUF checkpoint {file}: {error}") from error
        if reader.endianess != GGUFEndian.LITTLE:
            raise ImporterError(f"Native GGUF kernels require a little-endian checkpoint: {file}.")
        return reader

    def _initialize_tensor_views(self, arch):
        self._aliases: dict[str, str] = {}
        self._row_slices: dict[str, slice] = {}
        self._virtual_scales: dict[str, str] = {}
        self._infos: dict[str, RawTensorMeta] = {}
        self._configure_tensors(arch)
        self._config = self._build_config()

    def _configure_tensors(self, architecture: str) -> None:
        """Allow a typed checkpoint to add aliases and views of storage."""

    def _ple_sidecar(self, architecture: str, stem: str) -> Path | None:
        if (architecture and self._metadata(f"{architecture}.ple.layers")
                and "per_layer_token_embd.weight" not in self._raw):
            return self._find_ple_sidecar(stem)
        return None

    def _find_ple_sidecar(self, stem: str) -> Path:
        model_name = self._QUANT_SUFFIX.sub("", stem)
        base = f"ple-{model_name}"
        suffix = stem[len(model_name):]
        if suffix:
            preferred_suffixes = ("-IQ4_NL", suffix) if suffix.upper() == "-IQ4_XS" else (suffix,)
            for preferred_suffix in preferred_suffixes:
                preferred = self.path.with_name(f"{base}{preferred_suffix}.gguf")
                if preferred.is_file():
                    return preferred
        candidates = sorted(path for path in self.path.parent.glob("ple-*.gguf")
                            if path.is_file() and base in {path.stem, self._QUANT_SUFFIX.sub("", path.stem)})
        if not candidates:
            raise ImporterError(f"Missing GGUF PLE sidecar for {self.path.name}; expected {base}.gguf "
                                f"or {base}-<quant>.gguf in {self.path.parent}.")
        if len(candidates) > 1:
            names = ", ".join(path.name for path in candidates)
            raise ImporterError(f"Ambiguous GGUF PLE sidecars for {self.path.name}: {names}.")
        return candidates[0]

    @property
    def config(self) -> Mapping[str, Any]:
        return self._config

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(sorted((*self._raw.keys(), *self._aliases.keys(), *self._virtual_scales.keys())))

    def raw_tensor_meta(self, key: str) -> RawTensorMeta:
        if key in self._infos:
            return self._infos[key]
        virtual_base = self._virtual_scales.get(key)
        if virtual_base is not None:
            base = self.raw_tensor_meta(virtual_base)
            if len(base.shape) != 2:
                raise ImporterError(f"GGUF virtual scale source {virtual_base!r} is not a matrix.")
            shape = tuple((int(value) + 127) // 128 for value in base.shape)
            info = RawTensorMeta(key, "float32", shape, self.path.name)
            self._infos[key] = info
            return info
        raw_key = self._aliases.get(key, key)
        tensor = self._raw.get(raw_key)
        if tensor is None:
            raise ImporterError(f"GGUF tensor {key!r} is missing.")
        raw_type = str(tensor.tensor_type.name)
        shape = tuple(int(value) for value in reversed(tuple(tensor.shape)))
        physical_shape = tuple(int(value) for value in tensor.data.shape)
        shape, physical_shape = self._tensor_shapes(key, shape, physical_shape)
        if (rows := self._row_slices.get(key)) is not None:
            shape = (rows.stop - rows.start, *shape[1:])
            physical_shape = (shape[0], *physical_shape[1:])
        if raw_type in self._QUANTIZED:
            # Logical dimensions describe decoded matrix elements; storage
            # is explicitly packed UINT8, never an FP8 or dense weight tensor.
            dtype = "uint8"
        else:
            dtype = {
                "F32": "float32",
                "F16": "float16",
                "BF16": "bfloat16",
                "F64": "float32",
                "I8": "int32",
                "I16": "int32",
                "I32": "int32",
                "I64": "int64",
            }.get(raw_type)
            if dtype is None:
                raise ImporterError(f"GGUF tensor {key!r} uses unsupported storage type {raw_type!r}.")
        info = RawTensorMeta(
            key,
            dtype,
            shape,
            self._tensor_files[raw_key].name,
            quant_type=raw_type if raw_type in self._QUANTIZED else None,
            physical_shape=physical_shape,
        )
        self._infos[key] = info
        return info

    def _tensor_shapes(self, key, shape, physical_shape):
        return shape, physical_shape

    def load_tensor(self, key: str, *, device: str = "cpu"):
        info = self.raw_tensor_meta(key)
        if key in self._virtual_scales:
            try:
                import torch
            except ImportError as error:
                raise ImporterError("Loading GGUF virtual scales requires PyTorch.") from error
            return torch.ones(info.shape, dtype=torch.float32, device=device)
        if info.quant_type is not None:
            raise ImporterError(f"GGUF tensor {key!r} is packed as {info.quant_type}; "
                                "use a native quantized FlagMega kernel instead of loading a dequantized tensor.")
        tensor = self._raw[self._aliases.get(key, key)]
        try:
            import torch
        except ImportError as error:
            raise ImporterError("Loading scalar GGUF tensors requires PyTorch.") from error
        # gguf stores dimensions in reverse order.  Scalar tensors are the
        # only values currently materialized by the compiler-side loader.
        import numpy as np
        values = np.asarray(self._tensor_data(self._aliases.get(key, key)))
        if key in self._row_slices:
            values = values[self._row_slices[key]]
        if str(tensor.tensor_type.name) == "BF16":
            if values.dtype == np.uint8:
                values = values.view("<u2")
            values = (values.astype(np.uint32) << 16).view(np.float32)
        values = self._transform_loaded_values(key, values)
        # Scalar metadata is the only GGUF payload materialized by the loader;
        # copy the read-only memmap before handing it to PyTorch so callers do
        # not receive a tensor whose writes have undefined behavior.
        result = torch.from_numpy(np.array(values, copy=True, order="C")).reshape(info.shape)
        dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "int32": torch.int32,
            "int64": torch.int64,
        }[info.dtype_name]
        return result.to(device=device, dtype=dtype)

    def _tensor_data(self, raw_key):
        return self._raw[raw_key].data

    def _transform_loaded_values(self, key, values):
        return values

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

    def tensor_byte_range(self, key: str) -> TensorByteRange | None:
        info = self.raw_tensor_meta(key)
        raw = self._aliases.get(key, key)
        if info.quant_type is None and not (
            raw == "per_layer_token_embd.weight" and info.dtype_name == "bfloat16"
        ):
            return None
        tensor = self._raw[raw]
        offset, size = int(tensor.data_offset), int(tensor.n_bytes)
        if (rows := self._row_slices.get(key)) is not None:
            row_bytes = size // tensor.data.shape[0]
            offset += rows.start * row_bytes
            size = (rows.stop - rows.start) * row_bytes
        return TensorByteRange(self._tensor_files[raw], offset, size, info.quant_type)

    def attach_integrity_report(self, path: str | Path) -> None:
        sources = {source.name: source for source in self._digest_sources}

        def resolve_source(name):
            if name not in sources:
                raise ImporterError(f"Integrity report names an unknown GGUF shard: {name!r}.")
            return sources[name]

        self._source_digests.update(_integrity_digests(path, self.path, resolve_source))

    def source_file_digest(self, path: str | Path) -> str:
        source = Path(path).resolve()
        if source not in self._digest_sources:
            raise ImporterError(f"Digest source {source} is not a resolved checkpoint shard.")
        return _source_digest(source, self._source_digests)

    def cache_identity(self, keys: Iterable[str]) -> Mapping[str, Any]:
        stat = self.path.stat()
        tensors = []
        for key in sorted(set(str(value) for value in keys)):
            info = self.raw_tensor_meta(key)
            tensors.append({
                "key": key,
                "dtype": info.dtype_name,
                "shape": list(info.shape),
                "quant_type": info.quant_type,
                "physical_shape": None if info.physical_shape is None else list(info.physical_shape),
            })
        identity = {
            "schema": "flagmega.gguf-checkpoint-cache-identity/v2",
            "path": str(self.path),
            "device": stat.st_dev,
            "inode": stat.st_ino,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "tensors": tensors,
        }
        if len(self._readers) > 1:
            identity["shards"] = [
                {"path": str(path), "device": shard.st_dev, "inode": shard.st_ino,
                 "size": shard.st_size, "mtime_ns": shard.st_mtime_ns}
                for path in self._readers for shard in (path.stat(),)
            ]
        return identity

    def _metadata(self, key: str, default: Any = None) -> Any:
        return self._reader_metadata(self._reader, key, default)

    @staticmethod
    def _reader_metadata(reader, key: str, default: Any = None) -> Any:
        field = reader.get_field(key)
        if field is None:
            return default
        try:
            return field.contents()
        except Exception as error:
            raise ImporterError(f"Failed to decode GGUF metadata {key!r}: {error}") from error

    def _build_config(self) -> dict[str, Any]:
        architecture = self._metadata("general.architecture", "")
        gguf = {"architecture": architecture, "path": self.path.name}
        if not architecture or not self._metadata(f"{architecture}.ple.layers"):
            return {"gguf": gguf}

        # Older Python IR checkpoints only retain PLE layer IDs. Read the
        # original table geometry from GGUF without a model importer.
        def field(name, default=None):
            return self._metadata(f"{architecture}.{name}", default)

        ngram = field("ple.ngram_size", 2)
        per_ngram = field("ple.heads_per_ngram", 1)
        row_width = field("embedding_length_per_layer_input", 1)
        if any(type(value) is not int or value <= 0 for value in (ngram, per_ngram, row_width)) or ngram < 2:
            raise ImporterError("GGUF PLE n-gram dimensions must be positive.")
        heads = (ngram - 1) * per_ngram
        return {
            "vocab_size": self.raw_tensor_meta("token_embd.weight").shape[0],
            "eos_token_id": field("ple.eos_token_id", self._metadata("tokenizer.ggml.eos_token_id")),
            "ngram_size": ngram,
            "ngram_heads": heads,
            "heads_per_ngram": per_ngram,
            "ple_embed_dim": row_width * heads,
            "split_ngram_parts": 1,
            "gguf": {
                **gguf,
                "ple_tensor_key": "per_layer_token_embd.weight",
                "ple_layers": field("ple.layers"),
                "ple_multipliers": field("ple.layer_multipliers", ()),
                "ple_sizes": field("ple.head_vocab_sizes", ()),
                "ple_offsets": field("ple.head_offsets", ()),
            },
        }
