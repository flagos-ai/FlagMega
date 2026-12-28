# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Artifact-backed host lookup tables and cached row gathering."""

import os
from collections import OrderedDict
from contextlib import suppress
from functools import lru_cache

import numpy as np

from flagmega.ir.formats.host_fp8 import (
    dequantize_fp8_rows,
    dequantize_iq4_nl_rows,
    dequantize_q8_0_rows,
    fp8_values,
    q8_0_float_rows,
)
from flagmega.ir.formats.quantized import decode_native_rows
from flagmega.ir.schemas.states.speculative_verify import (
    LEGACY_VERIFY_TOKENS,
)
from flagmega.runtime.core.tensor_abi import (
    _torch,
)
from flagmega.runtime.memory.host_tables.ngram_hash import ngram_rows, ngram_rows_batch
from flagmega.runtime.memory.host_tables.pages import HostTablePages
from flagmega.runtime.memory.host_tables.row_helpers import (
    _HostRowFile,
    _PackedRowGather,
)


class ArtifactHostLookupTable(HostTablePages):
    """Gather packed rows into a reusable CPU tensor."""

    _CACHE_ROWS = 65536

    def __init__(self, sources, descriptor, *, eos, heads_per_ngram, external=False):
        torch = _torch()
        self._descriptor = descriptor
        self._eos = eos
        self._heads_per_ngram = heads_per_ngram
        self._sources = sources
        self._shards = shards = descriptor["shards"]
        self._shard_ends = tuple(shard["row_end"] for shard in shards)
        self._row_bytes = descriptor["row_bytes"]
        self._multipliers = tuple(descriptor["multipliers"])
        self._sizes = tuple(descriptor["sizes"])
        self._offsets = tuple(descriptor["offsets"])
        self._host = torch.empty(descriptor["host_shape"], dtype=getattr(torch, descriptor["host_dtype"]), device="cpu")
        self._host_bytes = memoryview(self._host.view(torch.uint8).numpy()).cast("B")
        self._files = {}
        self._q8_0 = descriptor.get("encoding") == "q8_0"
        self._native_encoding = descriptor.get("ggml_type") if descriptor.get("encoding") == "gguf" else None
        self._row_files = {}
        self._ram_lookup = self._q8_0 and os.environ.get("FLAGMEGA_PLE_RAM") == "1"
        self._packed_gather = _PackedRowGather()
        # The staging ABI can flatten all heads into a single activation row.
        self._out_row_bytes = (
            self._host_bytes.nbytes // len(self._sizes)
            if (self._q8_0 or self._native_encoding is not None)
            else 0
        )
        self._cache = OrderedDict()
        self._cached_row = lru_cache(maxsize=self._CACHE_ROWS)(self._read_row)
        for path in dict.fromkeys(sources[shard["source"]] for shard in shards):
            if external or self._native_encoding is not None:
                self._row_files[path] = _HostRowFile(path)
            else:
                with suppress(OSError, ValueError):
                    self._map_source(path)
        self._fp8 = self._fp8_table()

    def _fp8_table(self):
        """Return the rows and scaled values of a table with one FP8 shard, one scale and FP32 output."""
        if self._descriptor["host_dtype"] != "float32" or len(self._shards) != 1:
            return None
        shard, = self._shards
        scale = shard.get("weight_scale")
        mapped = self._files.get(self._sources[shard["source"]])
        if scale is None or scale["per_row"] or mapped is None:
            return None
        end = shard["offset"] + shard["row_end"] * self._row_bytes
        if end > len(mapped[1]):
            return None
        with self._read(scale, 0, 4) as weight_scale:
            values = fp8_values(weight_scale)
        self._fp8_owner = mapped[1][shard["offset"]:end]
        return np.frombuffer(self._fp8_owner, np.uint8).reshape(-1, self._row_bytes), values

    def device_table(self, device):
        """The FP8 rows and their values on ``device``, read once; None unless this is an FP8 table."""
        cached = getattr(self, "_device_table", None)
        if cached is not None or self._fp8 is None:
            return cached
        torch = _torch()
        table, values = self._fp8
        rows = torch.empty(table.shape, dtype=torch.uint8, device=device)
        flat, chunk = rows.view(-1), 64 << 20
        pinned = torch.empty((chunk,), dtype=torch.uint8, pin_memory=True)
        source = table.reshape(-1)
        for begin in range(0, source.size, chunk):
            count = min(chunk, source.size - begin)
            pinned[:count].numpy()[:] = source[begin:begin + count]
            flat[begin:begin + count].copy_(pinned[:count])
        self._device_table = rows, torch.from_numpy(np.ascontiguousarray(values, np.float32)).to(device)
        return self._device_table

    def device_rows(self, token, context):
        return ngram_rows(token, context, eos=self._eos, multipliers=self._multipliers, sizes=self._sizes,
                          offsets=self._offsets, heads_per_ngram=self._heads_per_ngram)


    def gather(self, token, context):
        self.gather_into(token, context, self._host_bytes)
        return self._host

    def gather_into(self, token, context, out_bytes):
        """Copy mapped rows into an existing writable byte buffer."""
        rows = ngram_rows(
            token, context, eos=self._eos, multipliers=self._multipliers, sizes=self._sizes,
            offsets=self._offsets, heads_per_ngram=self._heads_per_ngram,
        )
        self.gather_rows_into(rows, out_bytes)

    def gather_rows_into(self, rows, out_bytes, *, prefetched=False):
        """Copy pre-resolved row indices into an existing writable byte buffer."""
        if self._q8_0:
            self._gather_q8_rows(rows, out_bytes, prefetched=prefetched)
            return
        if self._native_encoding is not None:
            self._gather_native_rows(rows, out_bytes, prefetched=prefetched)
            return
        self._read_ahead(rows)
        if self._fp8 is not None:
            table, values = self._fp8
            np.take(values, table[rows], out=np.frombuffer(out_bytes, values.dtype).reshape(len(rows), -1), mode="clip")
            return
        for head, row in enumerate(rows):
            payload = self._cached_row(row)
            start = head * len(payload)
            out_bytes[start:start + len(payload)] = payload


    def gather_batch_into(self, tokens, context, output):
        self._gather_batch(tokens, context, output, packed=False)

    def gather_packed_batch_into(self, tokens, context, output):
        self._gather_batch(tokens, context, output, packed=True)

    @property
    def packed_token_bytes(self):
        return self._row_bytes * len(self._sizes)

    def _gather_batch(self, tokens, context, output, *, packed):
        import numpy as np

        options = dict(eos=self._eos, multipliers=self._multipliers, sizes=self._sizes,
                       offsets=self._offsets, heads_per_ngram=self._heads_per_ngram)
        if packed and tokens.numel() <= LEGACY_VERIFY_TOKENS:
            sequence = (*context, *tokens.tolist())
            width = len(context)
            indices = np.asarray([ngram_rows(sequence[i + width], sequence[i:i + width], **options)
                                  for i in range(tokens.numel())], dtype=np.int64).reshape(-1)
        else:
            indices = ngram_rows_batch(tokens, context, **options).flatten().numpy()
        destination = output.view(_torch().uint8).numpy().reshape(indices.size, -1)
        if self._row_files:
            if self._native_encoding is not None:
                self._gather_native_batch(indices, destination)
                return
            for position, row in enumerate(indices.tolist()):
                destination[position] = np.frombuffer(self._cached_row(row), dtype=np.uint8)
            return
        if not packed and self._q8_0 and self._shard_ends[-1] <= indices.size // 2:
            # The index fits in at most half as many entries as the batch, so
            # resolve duplicates directly and gather the decoded rows once.
            positions = np.zeros(self._shard_ends[-1], dtype=np.intp)
            positions[indices] = 1
            unique = np.flatnonzero(positions)
            positions[unique] = np.arange(len(unique), dtype=np.intp)
            decoded = np.empty((len(unique), destination.shape[1]), dtype=np.uint8)
            self._gather_mapped_batch(unique, decoded, sorted_unique=True)
            np.take(decoded, positions[indices], axis=0, out=destination, mode="clip")
            return
        self._gather_mapped_batch(indices, destination, packed=packed)

    def _gather_mapped_batch(self, indices, destination, *, sorted_unique=False, packed=False):
        import numpy as np

        start = 0
        for shard in self._shards:
            end = shard["row_end"]
            if len(self._shards) == 1:
                selected, local = slice(None), indices
            elif sorted_unique:
                selected = slice(*indices.searchsorted((start, end)))
                local = indices[selected] - start
            else:
                selected = np.flatnonzero((start <= indices) & (indices < end))
                local = indices[selected] - start
            if local.size:
                with self._read(shard, 0, shard["nbytes"]) as view:
                    source = np.frombuffer(view, dtype=np.uint8).reshape(end - start, self._row_bytes)
                    if packed:
                        if not self._ram_lookup and len(local) > 1:
                            self._prefetch_shard_rows(shard, local)
                        self._packed_gather.copy(source, local, destination, selected)
                    elif sorted_unique:
                        if not self._ram_lookup and len(local) > 1:
                            self._prefetch_shard_rows(shard, local, sorted_rows=True)
                        self._decode_q8_chunks(source, local, destination[selected], slice(None))
                    elif self._q8_0:
                        self._decode_q8_batch(shard, source, local, destination, selected)
                    else:
                        destination[selected] = self._decode_batch_shard(
                            shard, source[local], local, end - start, destination.shape[1],
                        )
                    del source
            start = end

    def _decode_q8_batch(self, shard, source, local, destination, selected):
        import numpy as np

        # Sample across tokens and heads before paying for a sort, since a
        # high-cardinality prompt is cheaper to gather directly.
        sample = local[::17]
        if np.unique(sample).size * 3 >= sample.size * 2:
            if not self._ram_lookup and len(local) > 1:
                self._prefetch_shard_rows(shard, local)
            self._decode_q8_chunks(source, local, destination, selected)
            return
        unique, inverse = np.unique(local, return_inverse=True)
        if not self._ram_lookup and len(unique) > 1:
            self._prefetch_shard_rows(shard, unique, sorted_rows=True)
        decoded = np.empty((len(unique), destination.shape[1]), dtype=np.uint8)
        self._decode_q8_chunks(source, unique, decoded, slice(None))
        if isinstance(selected, slice):
            np.take(decoded, inverse, axis=0, out=destination, mode="clip")
        else:
            destination[selected] = decoded[inverse]

    def _decode_q8_chunks(self, source, local, destination, selected):
        import numpy as np

        torch = _torch()
        dtype = self._descriptor["host_dtype"]
        width = destination.shape[1]

        def decode_range(start, end):
            chunk = local[start:end]
            packed = source[chunk]
            values = q8_0_float_rows(packed, len(packed))
            if dtype == "bfloat16":
                rounded = torch.from_numpy(values).to(torch.bfloat16).view(torch.uint16).numpy()
                # PyTorch and the host ABI use different BF16 NaN encodings.
                np.copyto(rounded, 0x7fc0, where=np.isnan(values))
                values = rounded.astype("<u2", copy=False)
            else:
                values = values.astype("<f4", copy=False)
            rows = slice(start, end) if isinstance(selected, slice) else selected[start:end]
            destination[rows] = values.view(np.uint8).reshape(len(packed), width)

        total = len(local)
        rows_per_chunk = max(1, 32768 // width)
        for start in range(0, total, rows_per_chunk):
            decode_range(start, min(start + rows_per_chunk, total))

    def _decode_batch_shard(self, shard, packed, local, size, output_width):
        import numpy as np

        dtype = self._descriptor["host_dtype"]
        if (scale := shard.get("weight_scale")) is not None:
            with self._read(scale, 0, scale["nbytes"]) as view:
                weights = np.frombuffer(view, dtype="<f4", count=size if scale["per_row"] else 1)
                scales = weights[local, None] if scale["per_row"] else weights.copy()
            decoded = dequantize_fp8_rows(packed, scales, dtype)
        else:
            return packed
        return np.frombuffer(decoded, dtype=np.uint8).reshape(local.size, output_width)


    def _decode_native_packed(self, packed, count):
        dtype = self._descriptor["host_dtype"]
        if self._native_encoding == "IQ4_NL":
            return dequantize_iq4_nl_rows(packed, count, dtype)
        if self._native_encoding == "Q8_0":
            return dequantize_q8_0_rows(packed, count, dtype)
        torch = _torch()
        tensor = torch.frombuffer(bytearray(packed), dtype=torch.uint8).reshape(count, self._row_bytes)
        decoded = decode_native_rows(tensor, self._native_encoding)
        if dtype == "bfloat16":
            return decoded.to(torch.bfloat16).view(torch.uint8).numpy().tobytes()
        return decoded.numpy().tobytes()

    def _gather_native_rows(self, rows, out_bytes, *, prefetched=False):
        cached = self._cache
        payloads = [cached.get(row) for row in rows]
        missing = dict.fromkeys(row for row, payload in zip(rows, payloads, strict=False) if payload is None)
        stride = self._out_row_bytes
        if missing:
            locations = [self._row_location(row) for row in missing]
            if not prefetched and len(locations) > 1:
                self._prefetch_locations(locations)
            packed = bytearray(len(missing) * self._row_bytes)
            for i, (shard, local) in enumerate(locations):
                start = i * self._row_bytes
                with self._read(shard, local * self._row_bytes, self._row_bytes) as payload:
                    packed[start:start + self._row_bytes] = payload
            decoded = self._decode_native_packed(packed, len(missing))
            for i, row in enumerate(missing):
                start = i * stride
                missing[row] = decoded[start:start + stride]
            cached.update(missing)
            while len(cached) > self._CACHE_ROWS:
                cached.popitem(last=False)
        for head, (row, payload) in enumerate(zip(rows, payloads, strict=False)):
            start = head * stride
            out_bytes[start:start + stride] = missing[row] if payload is None else payload

    def _gather_native_batch(self, indices, destination):
        if indices.size == 0:
            return
        unique, inverse = np.unique(indices, return_inverse=True)
        locations = [self._row_location(int(row)) for row in unique.tolist()]
        if len(locations) > 1:
            self._prefetch_locations(locations)
        width = destination.shape[1]
        decoded = np.empty((len(unique), width), dtype=np.uint8)
        rows_per_chunk = max(1, 256)
        for chunk_start in range(0, len(locations), rows_per_chunk):
            chunk_end = min(chunk_start + rows_per_chunk, len(locations))
            count = chunk_end - chunk_start
            packed = bytearray(count * self._row_bytes)
            for i, (shard, local) in enumerate(locations[chunk_start:chunk_end]):
                pos = i * self._row_bytes
                with self._read(shard, local * self._row_bytes, self._row_bytes) as payload:
                    packed[pos:pos + self._row_bytes] = payload
            chunk_bytes = self._decode_native_packed(packed, count)
            decoded[chunk_start:chunk_end] = np.frombuffer(chunk_bytes, dtype=np.uint8).reshape(count, width)
        np.take(decoded, inverse, axis=0, out=destination, mode="clip")

    def _gather_q8_rows(self, rows, out_bytes, *, prefetched=False):
        cached = self._cache
        payloads = [cached.get(row) for row in rows]
        missing = dict.fromkeys(row for row, payload in zip(rows, payloads, strict=False) if payload is None)
        stride = self._out_row_bytes
        if missing:
            locations = [self._row_location(row) for row in missing]
            if not self._ram_lookup and not prefetched and len(locations) > 1:
                self._prefetch_locations(locations)
            packed = bytearray(len(missing) * self._row_bytes)
            for i, (shard, local) in enumerate(locations):
                start = i * self._row_bytes
                with self._read(shard, local * self._row_bytes, self._row_bytes) as payload:
                    packed[start:start + self._row_bytes] = payload
            decoded = dequantize_q8_0_rows(packed, len(missing), self._descriptor["host_dtype"])
            for i, row in enumerate(missing):
                start = i * stride
                missing[row] = decoded[start:start + stride]
            cached.update(missing)
            while len(cached) > self._CACHE_ROWS:
                cached.popitem(last=False)
        for head, (row, payload) in enumerate(zip(rows, payloads, strict=False)):
            start = head * stride
            out_bytes[start:start + stride] = missing[row] if payload is None else payload


    def close(self):
        if self._fp8 is not None:
            self._fp8 = None
            self._fp8_owner.release()
        self._device_table = None
        if "_index_buffers" in self.__dict__:
            self._index_buffers.clear()
        self._packed_gather.close()
        self._cache.clear()
        self._cached_row.cache_clear()
        for source in self._row_files.values():
            source.close()
        self._host_bytes.release()
        for mapping, view in self._files.values():
            view.release()
            mapping.close()
        self._files.clear()
