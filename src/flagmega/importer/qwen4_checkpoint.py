# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compiler checkpoint adapter for original two-shard Qwen4 GGUF bytes."""
from __future__ import annotations

from contextlib import ExitStack
from hashlib import sha256
from dataclasses import dataclass
from enum import IntEnum
import math
import mmap
import os
from pathlib import Path
import struct
from types import MappingProxyType

from flagmega.errors import ImporterError as CheckpointError
from flagmega.importer.checkpoint import TensorByteRange, TensorInfo
from flagmega.ir.types import DType


class Encoding(IntEnum):
    F32 = 0
    F16 = 1
    Q8_0 = 8
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    IQ4_NL = 20
    IQ4_XS = 23
    BF16 = 30


# (logical elements, bytes) per original GGML block, never padded in a row.
BLOCKS = MappingProxyType({
    Encoding.F32: (1, 4), Encoding.F16: (1, 2), Encoding.BF16: (1, 2),
    Encoding.Q8_0: (32, 34), Encoding.Q4_K: (256, 144), Encoding.Q5_K: (256, 176),
    Encoding.Q6_K: (256, 210), Encoding.IQ4_NL: (32, 18), Encoding.IQ4_XS: (256, 136),
})
_L = (1 << 63) - 1           # Keep every byte offset representable as device int64.
_SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


@dataclass(frozen=True)
class TensorView:
    name: str
    shard: int
    shape: tuple[int, ...]  # GGML order: innermost K then output N then expert E.
    encoding: Encoding
    offset: int             # Absolute file offset, includes validated header alignment.

    @property
    def row_bytes(self) -> int:
        elems, size = BLOCKS[self.encoding]
        return self.shape[0] // elems * size

    @property
    def rows(self) -> int:
        return self.shape[1] if len(self.shape) >= 2 else 1

    @property
    def experts(self) -> int:
        return self.shape[2] if len(self.shape) == 3 else 1

    @property
    def nbytes(self) -> int:
        return self.row_bytes * self.rows * self.experts

    def row_offset(self, row: int, expert: int = 0) -> int:
        if not (type(row) is int and 0 <= row < self.rows and type(expert) is int and 0 <= expert < self.experts):
            raise CheckpointError(f'{self.name}: row or expert out of bounds ({row}, {expert})')
        return self.offset + (expert * self.rows + row) * self.row_bytes


class _Reader:
    def __init__(self, source: mmap.mmap, path: Path):
        self.source = source
        self.path = path
        self.pos = 0
        # This profile's main header is ~11 MB; reject malformed metadata without
        # scanning the weight payload or accepting arbitrary-sized array allocations.
        self.end = min(len(source), 64 << 20)

    def fail(self, what: str):
        raise CheckpointError(f'{self.path}: {what} at byte {self.pos}')

    def take(self, n: int) -> int:
        pos = self.pos
        if n < 0 or n > self.end - pos:
            self.fail('truncated or oversized GGUF header')
        self.pos += n
        return pos

    def value(self, kind: str):
        fmt = '<' + kind
        return struct.unpack_from(fmt, self.source, self.take(struct.calcsize(fmt)))[0]

    def text(self, *, keep=True):
        size = self.value('Q')
        start = self.take(size)
        if keep:
            try:
                return self.source[start:start + size].decode('utf-8')
            except UnicodeError:
                self.fail('invalid UTF-8 string')
        return None

    def metadata(self, keep: bool):
        kind = self.value('I')
        if kind == 8:
            return self.text(keep=keep)
        if kind == 9:
            elem, n = self.value('I'), self.value('Q')
            if n > 1_000_000 or (keep and n > 1024):
                self.fail('oversized metadata array')
            if elem == 8:
                if keep:
                    return tuple(self.text() for _ in range(n))
                for _ in range(n):
                    self.text(keep=False)
                return None
            if elem not in _SCALARS:
                self.fail('invalid metadata array element')
            fmt = _SCALARS[elem]
            if keep:
                return tuple(self.value(fmt) for _ in range(n))
            self.take(n * struct.calcsize('<' + fmt))
            return None
        if kind not in _SCALARS:
            self.fail('unknown GGUF metadata encoding')
        return self.value(_SCALARS[kind])

    def parse(self, shard: int) -> tuple[dict, dict[str, TensorView]]:
        start = self.take(4)
        if self.source[start:start + 4] != b'GGUF' or self.value('I') != 3:
            self.fail('expected little-endian GGUF v3')
        count, kv_count = self.value('Q'), self.value('Q')
        if not (0 < count <= 4096 and 0 < kv_count <= 4096):
            self.fail('invalid tensor or metadata count')
        meta = {}
        for _ in range(kv_count):
            key = self.text()
            if key in meta:
                self.fail(f'duplicate metadata {key!r}')
            meta[key] = self.metadata(not key.startswith('tokenizer.'))
        entries = {}
        for _ in range(count):
            name, ndim = self.text(), self.value('I')
            if not 1 <= ndim <= 3 or name in entries:
                self.fail(f'invalid rank or duplicate tensor {name!r}')
            shape = tuple(self.value('Q') for _ in range(ndim))
            try:
                encoding = Encoding(self.value('I'))
            except ValueError:
                self.fail(f'unsupported GGML encoding in {name!r}')
            offset = self.value('Q')
            if any(not 0 < dim <= _L for dim in shape) or shape[0] % BLOCKS[encoding][0]:
                self.fail(f'incomplete block or invalid shape in {name!r}')
            entries[name] = shape, encoding, offset
        alignment = meta.get('general.alignment', 32)
        if type(alignment) is not int or not 16 <= alignment <= 4096 or alignment & (alignment - 1):
            self.fail('invalid tensor alignment')
        data_start = (self.pos + alignment - 1) & -alignment
        views = {}
        prev_end = data_start
        for name, (shape, encoding, start) in sorted(entries.items(), key=lambda kv: kv[1][2]):
            view = TensorView(name, shard, shape, encoding, data_start + start)
            if (start % alignment or view.offset < prev_end or view.offset > _L
                    or view.nbytes > min(_L, len(self.source)) - view.offset):
                self.fail(f'unaligned, overlapping, or out-of-file tensor extent: {name!r}')
            prev_end = view.offset + view.nbytes
            views[name] = view
        return meta, views


def _names_for_trunk() -> dict[str, tuple[tuple[int, ...], Encoding]]:
    E = Encoding
    specs = {
        'token_embd.weight': ((2048, 248320), E.Q5_K),
        'output.weight': ((2048, 248320), E.Q6_K),
        'output_hc_down.weight': ((8192, 256), E.Q8_0),
        'output_hc_norm.weight': ((8192,), E.F32),
        'output_hc_up.weight': ((256, 8192), E.Q8_0),
        'per_layer_token_embd.weight': ((128, 160003584), E.IQ4_NL),
    }
    common = {
        'ffn_gate_inp.weight': ((2048, 256), E.F32),
        'ffn_gate_inp_shexp.weight': ((2048,), E.F32),
        'ffn_gate_exps.weight': ((2048, 512, 256), E.IQ4_XS),
        'ffn_up_exps.weight': ((2048, 512, 256), E.IQ4_XS),
        'ffn_down_exps.weight': ((512, 2048, 256), E.Q4_K),
        'ffn_gate_shexp.weight': ((2048, 512), E.Q8_0),
        'ffn_up_shexp.weight': ((2048, 512), E.Q8_0),
        'ffn_down_shexp.weight': ((512, 2048), E.Q8_0),
    }
    for block in ('attn', 'ffn'):
        common[f'hc_{block}_norm.weight'] = ((8192,), E.F32)
        common[f'hc_{block}_down_inject.weight'] = ((8192, 260), E.Q8_0)
        common[f'hc_{block}_up.weight'] = ((256, 8192), E.Q6_K)
    gdn = {
        'attn_qkv_gate.weight': ((2048, 12288), E.Q5_K),
        'ssm_beta_alpha.weight': ((2048, 64), E.Q8_0),
        'ssm_conv1d.weight': ((4, 8192), E.F32),
        'ssm_a': ((32,), E.F32),
        'ssm_dt.bias': ((32,), E.F32),
        'ssm_norm.weight': ((128,), E.F32),
        'ssm_out.weight': ((4096, 2048), E.Q8_0),
    }
    qsa = {
        'attn_q.weight': ((2048, 8192), E.Q8_0),
        'attn_k.weight': ((2048, 512), E.Q8_0),
        'attn_v.weight': ((2048, 512), E.Q8_0),
        'attn_output.weight': ((4096, 2048), E.Q8_0),
        'attn_q_norm.weight': ((256,), E.F32),
        'attn_k_norm.weight': ((256,), E.F32),
        'indexer.k_norm.weight': ((128,), E.F32),
        'indexer.q_norm.weight': ((128,), E.F32),
        'indexer.k_proj.weight': ((2048, 128), E.BF16),
        'indexer.q_proj.weight': ((2048, 512), E.BF16),
    }
    ple = {
        'ple_conv1d.weight': ((4, 8192), E.F16),
        'ple_key.weight': ((2048, 8192), E.BF16),
        'ple_norm_conv.weight': ((8192,), E.F32),
        'ple_norm_key.weight': ((8192,), E.F32),
        'ple_norm_query.weight': ((8192,), E.F32),
        'ple_value.weight': ((2048, 2048), E.BF16),
    }
    for i in range(40):
        for section in (common, qsa if i % 4 == 3 else gdn, ple if i == 1 else {}):
            for name, spec in section.items():
                specs[f'blk.{i}.{name}'] = spec
    return specs


def _names_for_mtp() -> dict[str, tuple[tuple[int, ...], Encoding]]:
    E = Encoding
    trunk = _names_for_trunk()
    body = {name.removeprefix('blk.3.'): (shape, E.Q5_K if encoding in (E.Q8_0, E.Q6_K, E.Q4_K, E.IQ4_XS) else encoding)
            for name, (shape, encoding) in trunk.items() if name.startswith('blk.3.')}
    body.update({
        'nextn.eh_proj.weight': ((4096, 2048), E.Q5_K),
        'nextn.enorm.weight': ((2048,), E.F32),
        'nextn.hnorm.weight': ((8192,), E.F32),
        'nextn.hc_head_norm.weight': ((8192,), E.F32),
        'nextn.hc_head_down.weight': ((8192, 256), E.Q5_K),
        'nextn.hc_head_up.weight': ((256, 8192), E.Q5_K),
    })
    return {f'blk.40.{name}': spec for name, spec in body.items()}


_MODEL_METADATA = {
    'block_count': 41, 'nextn_predict_layers': 1, 'embedding_length': 2048,
    'context_length': 1_048_576, 'attention.head_count': 16, 'attention.head_count_kv': 2,
    'attention.key_length': 256, 'attention.value_length': 256,
    'expert_count': 256, 'expert_used_count': 8, 'expert_feed_forward_length': 512,
    'expert_shared_feed_forward_length': 512, 'hyper_connection.count': 4,
    'hyper_connection.low_rank': 256, 'attention.indexer.head_count': 4,
    'attention.indexer.key_length': 128, 'attention.indexer.top_k': 2048,
    'attention.recurrent_layers': tuple(i % 4 != 3 and i < 40 for i in range(41)),
    'attention.compress_ratios': tuple(0 if i % 4 != 3 and i < 40 else 4 for i in range(41)),
    'rope.dimension_count': 64, 'rope.dimension_sections': (11, 11, 10, 0),
    'rope.freq_base': 10_000_000.0, 'ssm.conv_kernel': 4, 'ssm.state_size': 128,
    'ssm.group_count': 16, 'ssm.time_step_rank': 32, 'ssm.inner_size': 4096,
    'ple.layers': (1,), 'ple.ngram_size': 3, 'ple.heads_per_ngram': 8,
    'ple.conv_kernel': 4, 'ple.eos_token_id': 248044, 'embedding_length_per_layer_input': 128,
}


class Qwen4GGUFCheckpoint:
    """Validate two original GGUFs and expose byte ranges, not device uploads."""
    def __init__(self, first: str | Path, second: str | Path | None = None, *, include_mtp=False):
        if type(include_mtp) is not bool:
            raise CheckpointError('include_mtp must be a boolean.')
        a = Path(first).resolve()
        if second is None:
            suffix = '-00001-of-00002.gguf'
            if not a.name.endswith(suffix):
                raise CheckpointError('Expected shard 1 (-00001-of-00002.gguf) or an explicit second path.')
            second = a.with_name(a.name[:-len(suffix)] + '-00002-of-00002.gguf')
        self.paths = (a, Path(second).resolve())
        self._stack = ExitStack()
        try:
            maps, versions = [], {}
            for p in self.paths:
                stream = self._stack.enter_context(p.open('rb'))
                st = os.fstat(stream.fileno())
                versions[p] = self._stat_version(st)
                if st.st_size < 24:
                    raise CheckpointError(f'{p}: not a complete GGUF file')
                maps.append(self._stack.enter_context(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)))
            meta, tensors = _Reader(maps[0], self.paths[0]).parse(0)
            ext, ple = _Reader(maps[1], self.paths[1]).parse(1)
            for path, shard, md in zip(self.paths, (0, 1), (meta, ext), strict=True):
                if (md.get('split.no'), md.get('split.count'), md.get('split.tensors.count')) != (shard, 2, 912):
                    raise CheckpointError(f'{path}: wrong split identity')
            if (meta.get('general.architecture') != 'qwen4exp' or len(tensors) != 911
                    or tuple(ple) != ('per_layer_token_embd.weight',) or tensors.keys() & ple.keys()):
                raise CheckpointError('Unexpected Qwen4 split tensor inventory.')
            for key, expected in _MODEL_METADATA.items():
                if meta.get(f'qwen4exp.{key}') != expected:
                    raise CheckpointError(f'Unsupported Qwen4 metadata: {key} != {expected!r}')
            eps = meta.get('qwen4exp.attention.layer_norm_rms_epsilon', math.nan)
            if not math.isclose(eps, 1e-6, rel_tol=1e-7):
                raise CheckpointError('Unsupported Qwen4 normalization epsilon.')
            offsets = meta.get('qwen4exp.ple.head_offsets', ())
            sizes = meta.get('qwen4exp.ple.head_vocab_sizes', ())
            mult = meta.get('qwen4exp.ple.layer_multipliers', ())
            if (len(offsets) != 16 or len(sizes) != 16 or len(mult) != 3
                    or any(type(x) is not int or not 0 < x <= _L for x in (*sizes, *mult))
                    or offsets != tuple(sum(sizes[:i]) for i in range(16))
                    or sum(sizes) > 160003584):
                raise CheckpointError('Invalid Qwen4 PLE hash table bounds.')
            joined = tensors | ple
            trunk_schema = _names_for_trunk()
            schema = {**trunk_schema, **_names_for_mtp()} if include_mtp else trunk_schema
            selected = joined if include_mtp else {k: v for k, v in joined.items() if not k.startswith('blk.40.')}
            if selected.keys() != schema.keys():
                raise CheckpointError(f'Qwen4 tensor coverage differs: {sorted(selected.keys() ^ schema.keys())}')
            for name, spec in schema.items():
                view = selected[name]
                if (view.shape, view.encoding) != spec:
                    raise CheckpointError(f'{name}: expected {spec}, got {(view.shape, view.encoding)}')
            self.metadata = MappingProxyType(meta)
            self.tensors = MappingProxyType(selected)
            self.include_mtp = include_mtp
            self._versions = versions
            for p in self.paths:
                self._source(p)
            self._digests = {}
            self._stack.close()
        except OSError as exc:
            self._stack.close()
            raise CheckpointError(f'Could not open Qwen4 GGUF split: {exc}') from exc
        except BaseException:
            self._stack.close()
            raise

    @property
    def config(self):
        return {"model_type": "qwen4_native_gguf", "architectures": ["Qwen4ForCausalLM"],
                "gguf": dict(self.metadata), "num_hidden_layers": 40}

    @property
    def keys(self):
        return tuple(sorted(self.tensors))

    def tensor_info(self, key):
        view = self._get(key)
        logical = tuple(reversed(view.shape))
        if view.encoding in _DENSE:
            return TensorInfo(key, _DENSE[view.encoding], logical, self.paths[view.shard].name)
        if len(logical) < 2:
            raise CheckpointError(f'{key}: packed GGUF weights must be rows or expert rows')
        return TensorInfo(key, DType.UINT8, logical, self.paths[view.shard].name,
                          quant_type=view.encoding.name, physical_shape=(*logical[:-1], view.row_bytes))

    def _get(self, key):
        try:
            return self.tensors[key]
        except KeyError as exc:
            raise CheckpointError(f'Qwen4 tensor is absent or outside the text trunk: {key!r}') from exc

    def quantization_of(self, key):
        return self.tensor_info(key).quant_type

    @staticmethod
    def _stat_version(st):
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    def _version(self, path):
        return self._stat_version(path.stat())

    def _source(self, path):
        path = Path(path).resolve()
        if path not in self._versions or self._version(path) != self._versions[path]:
            raise CheckpointError(f'Unregistered or changed Qwen4 GGUF shard: {path}')
        return path

    def tensor_byte_range(self, key):
        view = self._get(key)
        source = self._source(self.paths[view.shard])
        return TensorByteRange(source, view.offset, view.nbytes, self.quantization_of(key))

    def source_file_digest(self, path):
        source = self._source(path)
        if source not in self._digests:
            h = sha256()
            with source.open('rb') as f:
                for chunk in iter(lambda: f.read(8 << 20), b''):
                    h.update(chunk)
            self._source(source)
            self._digests[source] = h.hexdigest()
        return self._digests[source]

    def cache_identity(self, keys):
        # Full split identity is bound even for an internal slice referencing one file.
        digests = [self.source_file_digest(p) for p in self.paths]
        entries = []
        for key in sorted(set(keys)):
            view = self._get(key)
            entries.append({"name": key, "shard": view.shard, "offset": view.offset, "size": view.nbytes,
                            "ggml_shape": list(view.shape), "encoding": view.encoding.name})
        return {"schema": "flagmega.qwen4exp-split-gguf/v1", "sha256": digests, "tensors": entries}

    def load_tensor(self, key, *, device='cpu'):
        # For an explicitly requested scalar/dense transform only. Packed rows
        # may never be materialized/dequantized by this provider.
        view = self._get(key)
        if view.encoding not in _DENSE or device != 'cpu':
            raise CheckpointError(f'{key}: use the original GGUF byte range in artifact construction')
        import torch
        source = self.tensor_byte_range(key)
        with source.path.open('rb') as stream:
            stream.seek(source.offset)
            data = bytearray(stream.read(source.nbytes))
        self._source(source.path)
        if len(data) != source.nbytes:
            raise CheckpointError(f'{key}: short GGUF tensor read')
        dtype = {Encoding.F32: torch.float32, Encoding.F16: torch.float16, Encoding.BF16: torch.bfloat16}[view.encoding]
        return torch.frombuffer(data, dtype=dtype).reshape(tuple(reversed(view.shape)))


_DENSE = {Encoding.F32: DType.FLOAT32, Encoding.F16: DType.FLOAT16, Encoding.BF16: DType.BFLOAT16}


def matches_qwen4_gguf(path):
    """Identify the native reader's split layout from bounded v3 metadata."""
    try:
        with Path(path).open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
            r = _Reader(mapping, Path(path))
            if len(mapping) < 24 or mapping[:4] != b'GGUF':
                return False
            r.take(4)
            if r.value('I') != 3:
                return False
            r.value('Q')
            n = r.value('Q')
            if not 0 < n <= 4096:
                return False
            identity = {}
            fields = {'general.architecture', 'split.no', 'split.count', 'split.tensors.count'}
            for _ in range(n):
                key = r.text()
                val = r.metadata(key in fields)
                if key in fields:
                    identity[key] = val
                    if identity.keys() == fields:
                        break
            return identity == {'general.architecture': 'qwen4exp', 'split.no': 0,
                                'split.count': 2, 'split.tensors.count': 912}
    except (ValueError, OSError, CheckpointError):
        return False
    return False
