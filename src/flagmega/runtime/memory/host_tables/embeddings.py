# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Token embedding sources for host staging."""

import ctypes
import mmap
import os
from collections import OrderedDict

import numpy as np

from flagmega.errors import RuntimeContractError
from flagmega.ir.formats.host_fp8 import (
    dequantize_q8_0_rows,
    q8_0_float_rows,
)
from flagmega.runtime.core.tensor_abi import (
    _torch,
)
from flagmega.runtime.memory.host_tables.row_helpers import (
    _HostRowFile,
    _PackedRowGather,
    _populate_lookup_mapping,
)


class ArtifactHostTokenEmbedding:
    """Keep the vocabulary in host memory and stage one decoded row per step."""

    _CACHE_ROWS = 4096

    def __init__(self, path, descriptor, vocab_size, *, pin_memory):
        torch = _torch()
        width = descriptor["host_shape"][1]
        self._q8_0 = descriptor.get("encoding") == "q8_0"
        self._ram_lookup = self._q8_0 and os.environ.get("FLAGMEGA_PLE_RAM") == "1"
        self._packed_gather = _PackedRowGather()
        self._host_dtype = descriptor.get("host_dtype", "bfloat16")
        dtype = getattr(torch, self._host_dtype)
        self._row_bytes = width * dtype.itemsize
        self._padding_idx = descriptor["padding_idx"]
        self._zeros = bytes(self._row_bytes)
        self._vocab_size = vocab_size
        self._packed_stride = descriptor["row_bytes"] if self._q8_0 else 0
        self._mapping = None
        self._q8_view = None
        self._q8_rows = None
        self._native_dequant = None
        self._embedding_address = None
        self._cache = OrderedDict()
        self._weight = None
        self._bytes = None
        try:
            if self._q8_0:
                import numpy as np

                offset = descriptor["offset"]
                expected_nbytes = vocab_size * self._packed_stride
                with open(path, "rb") as source:
                    self._mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
                if offset + expected_nbytes > len(self._mapping):
                    raise RuntimeContractError(f"Short host token embedding read from {path}.")
                if self._ram_lookup:
                    _populate_lookup_mapping(self._mapping)
                self._q8_view = memoryview(self._mapping)[offset:offset + expected_nbytes]
                self._q8_rows = np.frombuffer(self._q8_view, dtype=np.uint8).reshape(vocab_size, self._packed_stride)
            else:
                self._weight = torch.empty((vocab_size, width), dtype=dtype, device="cpu", pin_memory=pin_memory)
                self._bytes = memoryview(self._weight.view(torch.uint8).numpy()).cast("B")
                with open(path, "rb") as source:
                    source.seek(descriptor["offset"])
                    if source.readinto(self._bytes) != descriptor["nbytes"]:
                        raise RuntimeContractError(f"Short host token embedding read from {path}.")
        except BaseException:
            self.close()
            raise

    def gather_into(self, token, context, out_bytes):
        if token == self._padding_idx:
            out_bytes[:] = self._zeros
            return
        if self._q8_0:
            row_bytes = self._cache.get(token)
            if row_bytes is None:
                start = token * self._packed_stride
                row_bytes = dequantize_q8_0_rows(
                    self._q8_view[start:start + self._packed_stride], 1, self._host_dtype,
                )
                self._cache[token] = row_bytes
                if len(self._cache) > self._CACHE_ROWS:
                    self._cache.popitem(last=False)
            out_bytes[:] = row_bytes
            return
        start = token * self._row_bytes
        out_bytes[:] = self._bytes[start:start + self._row_bytes]

    def bind_native_dequant(self, dequant):
        self._native_dequant = dequant
        self._embedding_address = self._q8_rows.ctypes.data

    @property
    def native_draft_row_table(self):
        if self._embedding_address is None:
            return None
        padding = -1 if self._padding_idx is None else self._padding_idx
        return self._embedding_address, self._packed_stride // 34, padding

    def gather_anchor_into(self, token, out_bytes):
        if (self._native_dequant is None or token == self._padding_idx or token in self._cache
                or len(out_bytes) != self._row_bytes):
            self.gather_into(token, (), out_bytes)
            return
        address = ctypes.addressof(ctypes.c_uint8.from_buffer(out_bytes))
        self._native_dequant(self._embedding_address + token * self._packed_stride, address,
                             self._packed_stride // 34)
        self._cache[token] = bytes(out_bytes)
        if len(self._cache) > self._CACHE_ROWS:
            self._cache.popitem(last=False)

    @property
    def packed_token_bytes(self):
        return self._packed_stride

    def gather_packed_batch_into(self, tokens, context, output):
        indices = tokens.to(device="cpu", dtype=_torch().int64).numpy()
        destination = output.numpy()
        self._packed_gather.copy(self._q8_rows, indices, destination)
        if self._padding_idx is not None:
            destination[indices == self._padding_idx] = 0

    def gather_batch_into(self, tokens, context, output):
        torch = _torch()
        if self._q8_0:
            import numpy as np

            indices = tokens.to(device="cpu", dtype=torch.int64).reshape(-1).numpy()
            destination = output.view(torch.uint8).numpy().reshape(indices.size, self._row_bytes)
            if indices.size == 1 and destination.flags.c_contiguous:
                token = int(indices[0])
                if 0 <= token < self._vocab_size:
                    self.gather_into(token, context, memoryview(destination).cast("B"))
                    return
            if indices.size:
                unique, inverse = np.unique(indices, return_inverse=True)
                packed = self._q8_rows[unique]
                values = q8_0_float_rows(packed, len(unique))
                if self._host_dtype == "bfloat16":
                    rounded = torch.from_numpy(values).to(torch.bfloat16).view(torch.uint16).numpy()
                    np.copyto(rounded, 0x7fc0, where=np.isnan(values))
                    decoded = rounded.astype("<u2", copy=False).view(np.uint8).reshape(len(unique), self._row_bytes)
                else:
                    decoded = values.astype("<f4", copy=False).view(np.uint8).reshape(len(unique), self._row_bytes)
                np.take(decoded, inverse, axis=0, out=destination, mode="clip")
            if self._padding_idx is not None:
                output.masked_fill_((tokens == self._padding_idx)[:, None], 0)
            return
        torch.index_select(self._weight, 0, tokens, out=output)
        if self._padding_idx is not None:
            output.masked_fill_((tokens == self._padding_idx)[:, None], 0)

    def close(self):
        self._packed_gather.close()
        self._cache.clear()
        self._q8_rows = None
        if self._q8_view is not None:
            self._q8_view.release()
            self._q8_view = None
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None
        if self._bytes is not None:
            self._bytes.release()
            self._bytes = None
        self._weight = None

class ExternalHostTokenEmbedding:
    """Decode only the requested Q8_0 rows, using bounded reads from SSD."""

    _CACHE_ROWS = 4096

    def __init__(self, path, descriptor):
        self._source = _HostRowFile(path)
        self._descriptor = descriptor
        self._host_dtype = descriptor.get("host_dtype", "bfloat16")
        dtype = getattr(_torch(), self._host_dtype)
        self._out_row_bytes = descriptor["host_shape"][1] * dtype.itemsize
        self._zeros = bytes(self._out_row_bytes)
        self._cache = OrderedDict()

    def gather_into(self, token, context, out_bytes):
        descriptor = self._descriptor
        if token == descriptor["padding_idx"]:
            out_bytes[:] = self._zeros
            return
        cached = self._cache.get(token)
        if cached is not None:
            self._cache.move_to_end(token)
            out_bytes[:] = cached
            return
        row_bytes = descriptor["row_bytes"]
        relative = token * row_bytes
        if relative < 0 or relative + row_bytes > descriptor["nbytes"]:
            raise RuntimeContractError("Host token embedding index is out of bounds.")
        payload = self._source.read(descriptor["offset"] + relative, row_bytes)
        decoded = dequantize_q8_0_rows(payload, 1, self._host_dtype)
        self._cache[token] = decoded
        if len(self._cache) > self._CACHE_ROWS:
            self._cache.popitem(last=False)
        out_bytes[:] = decoded

    def gather_batch_into(self, tokens, context, output):
        torch = _torch()
        descriptor = self._descriptor
        row_bytes = descriptor["row_bytes"]
        base_offset = descriptor["offset"]
        nbytes = descriptor["nbytes"]
        padding_idx = descriptor["padding_idx"]
        indices = tokens.to(device="cpu", dtype=torch.int64).reshape(-1).numpy()
        destination = output.view(torch.uint8).numpy().reshape(indices.size, self._out_row_bytes)
        if indices.size == 0:
            return
        unique, inverse = np.unique(indices, return_inverse=True)
        for token in unique.tolist():
            if token == padding_idx:
                continue
            relative = token * row_bytes
            if relative < 0 or relative + row_bytes > nbytes:
                raise RuntimeContractError("Host token embedding index is out of bounds.")
            self._source.advise_willneed(base_offset + relative, row_bytes)
        decoded = np.empty((len(unique), self._out_row_bytes), dtype=np.uint8)
        valid_positions = []
        packed = bytearray()
        for pos, token in enumerate(unique.tolist()):
            if token == padding_idx:
                decoded[pos] = 0
                continue
            cached = self._cache.get(token)
            if cached is not None:
                decoded[pos] = np.frombuffer(cached, dtype=np.uint8)
                continue
            packed.extend(self._source.read(base_offset + token * row_bytes, row_bytes))
            valid_positions.append((pos, token))
        if valid_positions:
            raw_decoded = dequantize_q8_0_rows(packed, len(valid_positions), self._host_dtype)
            stride = self._out_row_bytes
            for idx, (pos, token) in enumerate(valid_positions):
                row_slice = raw_decoded[idx * stride:(idx + 1) * stride]
                decoded[pos] = np.frombuffer(row_slice, dtype=np.uint8)
                self._cache[token] = row_slice
            while len(self._cache) > self._CACHE_ROWS:
                self._cache.popitem(last=False)
        np.take(decoded, inverse, axis=0, out=destination, mode="clip")

    def close(self):
        self._cache.clear()
        self._source.close()
