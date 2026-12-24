# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile-time packed readonly data (``assets/rdata.bin``) for SpacemiT K3.

All hardware panel layouts (``Q4PanelV2``, ``Q8PanelV2`` + compact tail,
``BF16Ime2Panel``, ``BF16PanelV2``, ``F32Panel``, opt-in dense ``Q8`` panels,
and grouped GDN convolution weights) as well as IR ``constant_recipes`` are
packed once at compile time into a single 64-byte-aligned ``assets/rdata.bin``
image. The native K3 runtime maps ``assets/rdata.bin`` read-only with zero
runtime repacking or disk caches.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from flagmega.contracts.codegen import RDATA_PACKED_INDEX_SCHEMA
from flagmega.errors import ArtifactError
from flagmega.evaluator.backends.numpy_backend import materialize_numpy_recipe
from flagmega.io.file_integrity import clone_file, hash_file, write_json_atomic
from flagmega.ir import DistributedBufferStorageKind, IRModule, logical_type, verify_buffer_plan, verify_module
from flagmega.ir.schemas.pinned_readonly import is_readonly_view
from flagmega.ir.types import data_type_to_data

K3_TARGET = "spacemit-k3"
PANEL_ALIGNMENT = 64
Q4_PANEL_N = 32
Q8_PANEL_N = 32
Q4_BLOCK_BYTES = 144
Q4_PANEL_BYTES = Q4_PANEL_N * 148
Q8_BLOCK_BYTES = 34
Q8_PANEL_BYTES = Q8_PANEL_N * 34
Q8_HC_DOWN_COLS = 8 * Q8_PANEL_N
Q8_HC_DOWN_BLOCKS = 256
Q8_HC_DOWN_PANEL_BYTES = 9 * Q8_HC_DOWN_BLOCKS * Q8_PANEL_BYTES
IME_COLS = 32
LOW_SCALE = 2048.0

_VALID_PANEL_KINDS = frozenset({
    "none",
    "q4_panel_v2",
    "q8_panel_v2",
    "q8_panel_v2_tail",
    "bf16_panel_v2",
    "bf16_outer",
    "bf16_ime2",
    "bf16_ime2_dual_q8",
    "f32_panel",
    "dense_q8",
    "dense_q8_tail",
    "gdn_conv",
})
_HASH_CHUNK_BYTES = 8 * 1024 * 1024


# ---------------------------------------------------------------------------
# Shape predicates matching panels.h


def q8_hc_down_tail_bytes(cols: int, blocks: int) -> int:
    if blocks == Q8_HC_DOWN_BLOCKS and Q8_HC_DOWN_COLS < cols < Q8_HC_DOWN_COLS + Q8_PANEL_N:
        return (cols - Q8_HC_DOWN_COLS) * blocks * Q8_BLOCK_BYTES
    return 0


def ime2_bf16_shape(k: int, n: int) -> bool:
    return (
        (k == 8192 and n in (256, 260))
        or (k == 256 and n == 8192)
        or (k == 2048 and n in (128, 512))
    )


def bf16_ime2_tile_width(k: int, n: int) -> int:
    if k == 2048 and n == 128:
        return 16
    if (k == 8192 and n == 260) or (k == 256 and n == 8192) or (k == 2048 and n == 512):
        return 32
    return 0


def bf16_outer_width(k: int, n: int) -> int:
    if k == 256 and n >= 1024 and n % 1024 == 0:
        return 128
    if k >= 2048 and k % 1024 == 0 and 256 < n < 288:
        return 32
    return 0


def router_shape(k: int, n: int) -> bool:
    return k == 2048 and n == 256


def dense_q8_panel_enabled(encoding: str, rows: int, width: int) -> bool:
    if encoding == "BF16" and bf16_ime2_tile_width(width, rows):
        return os.environ.get("FLAGMEGA_K3_Q8_BF16_PANELS") == "1"
    if encoding == "F32" and router_shape(width, rows):
        return os.environ.get("FLAGMEGA_K3_Q8_ROUTER_PANEL") == "1"
    return False


# ---------------------------------------------------------------------------
# Exact vectorized NumPy panel packers (bit-identical to panels.h)


def _expand_bf16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _ime2_input_scale(peak: float) -> float:
    if not math.isfinite(peak):
        return 0.0
    if peak == 0.0:
        return 1.0
    _, exponent = math.frexp(peak)
    ilogb = exponent - 1
    shift = max(-113, min(100, 14 - ilogb))
    return math.ldexp(1.0, shift)


def bf16_ime2_weight_scale(raw_u16: np.ndarray, k: int, n: int) -> float:
    lanes = bf16_ime2_tile_width(k, n)
    if not lanes:
        return 0.0
    flat = raw_u16.reshape(n, k)
    full_cols = (n // lanes) * lanes
    if full_cols < n:
        tail = np.abs(_expand_bf16(flat[full_cols:]))
        if not bool(np.all(tail <= np.float32(65504.0))):
            return 0.0
    return ime2_bf16_weight_scale(flat)


def ime2_bf16_weight_scale(raw_u16: np.ndarray) -> float:
    if raw_u16.size == 0:
        return 1.0
    maximum = int(np.max(raw_u16 & np.uint16(0x7FFF)))
    hi = float(np.uint32(maximum << 16).view(np.float32))
    scale = _ime2_input_scale(hi)
    return scale if scale and hi * scale <= 65504.0 else 0.0


def ime2_f32_weight_scale(raw_f32: np.ndarray) -> float:
    if raw_f32.size == 0:
        return 1.0
    if not bool(np.all(np.isfinite(raw_f32))):
        return 0.0
    hi = float(np.max(np.abs(raw_f32)))
    scale = _ime2_input_scale(hi)
    return scale if scale and hi * scale <= 65504.0 else 0.0


def pack_q4_v2(raw_u8: np.ndarray, experts: int, rows: int, k_blocks: int) -> np.ndarray:
    """Pack canonical Q4_K blocks [E, N, K_blocks, 144] into Q4PanelV2 bytes."""
    tiles = (rows + Q4_PANEL_N - 1) // Q4_PANEL_N
    padded_rows = tiles * Q4_PANEL_N
    src = raw_u8.reshape(experts, rows, k_blocks, Q4_BLOCK_BYTES)
    if padded_rows > rows:
        padded = np.zeros((experts, padded_rows, k_blocks, Q4_BLOCK_BYTES), dtype=np.uint8)
        padded[:, :rows, :, :] = src
        src = padded
    # [E, tiles, k_blocks, 32, 144]
    blk = src.reshape(experts, tiles, Q4_PANEL_N, k_blocks, Q4_BLOCK_BYTES).transpose(0, 1, 3, 2, 4)
    out = np.empty((experts, tiles, k_blocks, Q4_PANEL_BYTES), dtype=np.uint8)
    out[..., 0:64] = blk[..., 0:2].reshape(experts, tiles, k_blocks, 64)
    out[..., 64:128] = blk[..., 2:4].reshape(experts, tiles, k_blocks, 64)
    s = blk[..., 4:16]  # [..., 32, 12]
    scales = np.empty((experts, tiles, k_blocks, 8, Q4_PANEL_N), dtype=np.uint8)
    mins = np.empty((experts, tiles, k_blocks, 8, Q4_PANEL_N), dtype=np.uint8)
    for g in range(4):
        scales[..., g, :] = s[..., g] & np.uint8(63)
        mins[..., g, :] = s[..., g + 4] & np.uint8(63)
    for g in range(4, 8):
        scales[..., g, :] = (s[..., g + 4] & np.uint8(15)) | ((s[..., g - 4] >> np.uint8(6)) << np.uint8(4))
        mins[..., g, :] = (s[..., g + 4] >> np.uint8(4)) | ((s[..., g] >> np.uint8(6)) << np.uint8(4))
    out[..., 128:384] = scales.reshape(experts, tiles, k_blocks, 256)
    out[..., 384:640] = mins.reshape(experts, tiles, k_blocks, 256)
    # qs: 4 pairs of groups, each 32 bytes = 16 pairs of (2*k, 2*k+1)
    q = blk[..., 16:144].reshape(experts, tiles, k_blocks, Q4_PANEL_N, 4, 16, 2)
    low = (q[..., 0] & np.uint8(15)) | ((q[..., 1] & np.uint8(15)) << np.uint8(4))
    high = ((q[..., 0] >> np.uint8(4)) & np.uint8(15)) | (((q[..., 1] >> np.uint8(4)) & np.uint8(15)) << np.uint8(4))
    # Stack [low, high] into 8 groups -> [E, tiles, k_blocks, 32, 8, 16] -> transpose to [..., 8, 32, 16]
    paired = np.stack((low, high), axis=5).reshape(experts, tiles, k_blocks, Q4_PANEL_N, 8, 16)
    out[..., 640:Q4_PANEL_BYTES] = paired.transpose(0, 1, 2, 4, 3, 5).reshape(experts, tiles, k_blocks, 4096)
    return out.reshape(-1)


def pack_q8_v2(raw_u8: np.ndarray, rows: int, k_blocks: int) -> tuple[np.ndarray, bool]:
    """Pack canonical Q8_0 blocks [N, K_blocks, 34] into Q8PanelV2 (+ optional compact tail)."""
    tiles = (rows + Q8_PANEL_N - 1) // Q8_PANEL_N
    padded_rows = tiles * Q8_PANEL_N
    src = raw_u8.reshape(rows, k_blocks, Q8_BLOCK_BYTES)
    if padded_rows > rows:
        padded = np.zeros((padded_rows, k_blocks, Q8_BLOCK_BYTES), dtype=np.uint8)
        padded[:rows, :, :] = src
        blk_src = padded
    else:
        blk_src = src
    blk = blk_src.reshape(tiles, Q8_PANEL_N, k_blocks, Q8_BLOCK_BYTES).transpose(0, 2, 1, 3)
    out = np.empty((tiles, k_blocks, Q8_PANEL_BYTES), dtype=np.uint8)
    out[..., 0:64] = blk[..., 0:2].reshape(tiles, k_blocks, 64)
    # qs[4][2][8][16]: blk[..., 2:34] has shape [tiles, k_blocks, 32, 32] -> [tiles, k_blocks, 4, 8, 2, 16]
    qs = blk[..., 2:34].reshape(tiles, k_blocks, 4, 8, 2, 16).transpose(0, 1, 2, 4, 3, 5)
    out[..., 64:Q8_PANEL_BYTES] = qs.reshape(tiles, k_blocks, 1024)
    flat = out.reshape(-1)
    tail_bytes = q8_hc_down_tail_bytes(rows, k_blocks)
    if tail_bytes:
        tail = np.ascontiguousarray(src[Q8_HC_DOWN_COLS:rows]).reshape(-1)
        assert tail.nbytes == tail_bytes
        return np.concatenate((flat, tail)), True
    return flat, False


def pack_bf16_ime2(raw_u16: np.ndarray, k: int, n: int) -> tuple[np.ndarray, float] | None:
    """Pack BF16 [N, K] into scaled FP16 IME2 tiles matching panels.h:pack_bf16_ime2_tile."""
    width = bf16_ime2_tile_width(k, n)
    if not width:
        return None
    scale = bf16_ime2_weight_scale(raw_u16, k, n)
    if not scale:
        return None
    src = raw_u16.reshape(n, k)
    f32 = _expand_bf16(src)
    full_cols = (n // width) * width
    out = np.empty(n * k, dtype=np.float16)
    if full_cols:
        tiles = full_cols // width
        # [tiles, width, k // 8, 8] -> [tiles, k // 8, width, 8]
        packed = (f32[:full_cols].reshape(tiles, width, k // 8, 8).transpose(0, 2, 1, 3)
                  * np.float32(scale)).astype(np.float16)
        out[: full_cols * k] = packed.reshape(-1)
    if full_cols < n:
        out[full_cols * k :] = f32[full_cols:].astype(np.float16).reshape(-1)
    return out.view(np.uint8), float(np.float32(1.0) / np.float32(scale))


def pack_bf16_panel_v2(raw_u16: np.ndarray, k: int, n: int) -> tuple[np.ndarray, bool]:
    """Pack BF16 [N, K] into BF16PanelV2 (outer or 16-lane) + optional IME2 extra."""
    src = raw_u16.reshape(n, k)
    outer = bf16_outer_width(k, n)
    tile_width = outer if outer else 16
    chunks = []
    tail_start = (n // 32) * 32
    for col in range(0, n, tile_width):
        lanes = min(tile_width, n - col)
        tile = src[col : col + lanes]
        if outer == 32 and col >= tail_start:
            chunks.append(np.ascontiguousarray(tile).reshape(-1))
        else:
            chunks.append(np.ascontiguousarray(tile.T).reshape(-1))
    body = np.concatenate(chunks).view(np.uint8)
    if not ime2_bf16_shape(k, n):
        return body, bool(outer)
    scale = ime2_bf16_weight_scale(src)
    output_scale = np.float32(1.0 / scale) if scale else np.float32(0.0)
    extra = np.zeros(n * k, dtype=np.float16)
    if scale:
        f32 = _expand_bf16(src)
        pos = 0
        for col in range(0, n, IME_COLS):
            lanes = min(IME_COLS, n - col)
            packed = (f32[col : col + lanes].reshape(lanes, k // 8, 8).transpose(1, 0, 2)
                      * np.float32(scale)).astype(np.float16).reshape(-1)
            extra[pos : pos + packed.size] = packed
            pos += packed.size
    return np.concatenate((
        body,
        extra.view(np.uint8),
        np.array([output_scale], dtype=np.float32).view(np.uint8),
    )), bool(outer)


def pack_f32_panel(raw_f32: np.ndarray, k: int, n: int) -> np.ndarray:
    """Pack F32 [N, K] into F32Panel (32-lane) + hi/lo FP16 IME2 extra for router shapes."""
    src = raw_f32.reshape(n, k).astype(np.float32, copy=False)
    chunks = []
    for col in range(0, n, 32):
        lanes = min(32, n - col)
        chunks.append(np.ascontiguousarray(src[col : col + lanes].T).reshape(-1))
    body = np.concatenate(chunks).view(np.uint8)
    if not router_shape(k, n):
        return body
    scale = ime2_f32_weight_scale(src)
    output_scale = np.float32(1.0 / scale) if scale else np.float32(0.0)
    hi_buf = np.zeros(n * k, dtype=np.float16)
    lo_buf = np.zeros(n * k, dtype=np.float16)
    if scale:
        scaled = src.reshape(n // IME_COLS, IME_COLS, k // 8, 8).transpose(0, 2, 1, 3) * np.float32(scale)
        subnormal = np.abs(scaled) < np.float32(math.ldexp(1.0, -14))
        hi = np.where(subnormal, np.float16(0.0), scaled.astype(np.float16))
        lo = ((scaled - hi.astype(np.float32)) * np.float32(LOW_SCALE)).astype(np.float16)
        hi_buf[:] = hi.reshape(-1)
        lo_buf[:] = lo.reshape(-1)
    return np.concatenate((
        body,
        hi_buf.view(np.uint8),
        lo_buf.view(np.uint8),
        np.array([output_scale], dtype=np.float32).view(np.uint8),
    ))


def pack_dense_q8(raw: np.ndarray, encoding: str, rows: int, width: int) -> tuple[np.ndarray, bool] | None:
    """Quantize BF16/F32 [N, K] into Q8PanelV2 (+ optional compact tail) matching runtime.h."""
    if width % 32 != 0:
        return None
    f32 = (
        _expand_bf16(raw.reshape(rows, width))
        if encoding == "BF16"
        else raw.reshape(rows, width).astype(np.float32, copy=False)
    )
    if not bool(np.all(np.isfinite(f32))):
        return None
    blocks = width // 32
    grouped = f32.reshape(rows, blocks, 32)
    peak = np.max(np.abs(grouped), axis=2)
    scale = peak / np.float32(127.0)
    if bool(np.any(scale > np.float32(65504.0))):
        return None
    scale16 = scale.astype(np.float16)
    rounded_scale = scale16.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.where(rounded_scale[..., None] > np.float32(0.0),
                       np.minimum(np.float32(127.0), np.abs(grouped) / rounded_scale[..., None]),
                       np.float32(0.0))
    rounded = np.rint(mag).astype(np.int32)
    qs = np.where(grouped < np.float32(0.0), -rounded, rounded).astype(np.int8)
    canonical = np.empty((rows, blocks, Q8_BLOCK_BYTES), dtype=np.uint8)
    canonical[..., 0:2] = scale16.view(np.uint8).reshape(rows, blocks, 2)
    canonical[..., 2:34] = qs.view(np.uint8)
    return pack_q8_v2(canonical, rows, blocks)


def pack_gdn_conv(raw_f32: np.ndarray, channels: int) -> np.ndarray:
    """Group F32 GDN conv weights [C, 1, 4] into [C/8, 4, 8] float32 bytes."""
    src = raw_f32.reshape(channels // 8, 8, 4).astype(np.float32, copy=False)
    return np.ascontiguousarray(src.transpose(0, 2, 1)).view(np.uint8).reshape(-1)


# ---------------------------------------------------------------------------
# Streaming packed image writer & compile-time packer


class _PackedImageWriter:
    def __init__(self, stream) -> None:
        self._stream = stream
        self._hasher = hashlib.sha256()
        self.position = 0

    def align(self, alignment: int = PANEL_ALIGNMENT) -> None:
        rem = self.position % alignment
        if rem:
            pad = bytes(alignment - rem)
            self._stream.write(pad)
            self._hasher.update(pad)
            self.position += len(pad)

    def write(self, data: np.ndarray | bytes | memoryview) -> tuple[int, int]:
        self.align(PANEL_ALIGNMENT)
        start = self.position
        view = (
            memoryview(np.ascontiguousarray(data).view(np.uint8)).cast("B")
            if isinstance(data, np.ndarray)
            else memoryview(data).cast("B")
        )
        total = len(view)
        for pos in range(0, total, _HASH_CHUNK_BYTES):
            chunk = view[pos : pos + _HASH_CHUNK_BYTES]
            self._stream.write(chunk)
            self._hasher.update(chunk)
        self.position += total
        return start, total

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()


def _index_digest(index: Mapping[str, object]) -> str:
    content = {key: value for key, value in index.items() if key != "index_sha256"}
    raw = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _checkpoint_storage_key(module: IRModule, output_key: str) -> str | None:
    for recipe in module.constant_recipes:
        if output_key not in recipe.outputs:
            continue
        node = recipe.node_map[output_key]
        while node.op in {"distributed.sharded_view", "tensors.reshape"} and len(node.inputs) == 1:
            node = recipe.node_map[node.inputs[0]]
        if node.op == "builtin.weight":
            return str(node.attrs["key"])
        return None
    return None


def _compact_bf16_source_key(module: IRModule, key: str) -> str | None:
    """Return the underlying BF16 checkpoint weight key for a pure cast(bf16 -> f32) recipe."""
    for recipe in module.constant_recipes:
        if key not in recipe.outputs:
            continue
        node = recipe.node_map[key]
        if logical_type(node.type).dtype.value != "float32":
            return None
        saw_cast = False
        while len(node.inputs) == 1 and node.op in {"tensors.cast", "distributed.sharded_view", "tensors.reshape"}:
            if node.op == "tensors.cast":
                if logical_type(node.type).dtype.value != "float32":
                    return None
                saw_cast = True
            node = recipe.node_map[node.inputs[0]]
        if saw_cast and node.op == "builtin.weight" and logical_type(node.type).dtype.value == "bfloat16":
            return str(node.attrs["key"])
        return None
    return None


def _resolve_encoding(checkpoint: Any, key: str, byte_range: Any) -> str:
    if byte_range is not None and getattr(byte_range, "encoding", None):
        return str(byte_range.encoding)
    raw_meta_fn = getattr(checkpoint, "raw_tensor_meta", None)
    if callable(raw_meta_fn):
        meta = raw_meta_fn(key)
        if getattr(meta, "quant_type", None):
            return str(meta.quant_type)
        return _DTYPE_TO_ENCODING.get(str(meta.dtype_name), "")
    info = checkpoint.tensor_info(key)
    if getattr(info, "quant_type", None):
        return str(info.quant_type)
    dtype_val = getattr(info, "dtype_name", None) or info.dtype.value
    return _DTYPE_TO_ENCODING.get(str(dtype_val), "")


def _read_raw_bytes(checkpoint: Any, key: str) -> tuple[np.ndarray, str]:
    """Read raw tensor bytes + GGML/scalar encoding string from checkpoint."""
    byte_range_fn = getattr(checkpoint, "tensor_byte_range", None)
    byte_range = byte_range_fn(key) if callable(byte_range_fn) else None
    encoding = _resolve_encoding(checkpoint, key, byte_range)
    if byte_range is not None:
        with Path(byte_range.path).open("rb") as handle:
            handle.seek(byte_range.offset)
            buf = np.frombuffer(handle.read(byte_range.nbytes), dtype=np.uint8).copy()
        return buf, encoding
    tensor = checkpoint.load_tensor(key, device="cpu")
    if isinstance(tensor, np.ndarray):
        arr = np.ascontiguousarray(tensor)
    else:
        arr = tensor.detach().cpu().contiguous().reshape(-1).view(
            __import__("torch").uint8
        ).numpy()
    return arr.view(np.uint8).reshape(-1), encoding


_DTYPE_TO_ENCODING = {
    "float32": "F32",
    "bfloat16": "BF16",
    "float16": "F16",
    "int32": "I32",
    "int64": "I64",
    "uint8": "U8",
}


def _collect_bucket_flags(bucket_descriptors: Sequence[Mapping[str, object]]) -> tuple[set[str], set[str]]:
    if not bucket_descriptors:
        return set(), set()
    compact: set[str] = set()
    unused_sets: list[set[str]] = []
    for desc in bucket_descriptors:
        codegen = desc.get("codegen") if isinstance(desc, Mapping) else None
        runner = codegen.get("native_runner") if isinstance(codegen, Mapping) else None
        if not isinstance(runner, Mapping):
            continue
        compact.update(str(k) for k in runner.get("compact_readonly", ()))
        unused_sets.append({str(k) for k in runner.get("unused_readonly", ())})
    unused = set.intersection(*unused_sets) if unused_sets else set()
    return compact, unused


def _cache_key(
    module: IRModule,
    checkpoint: Any,
    compact_keys: set[str],
    unused_keys: set[str],
) -> str | None:
    identity = getattr(checkpoint, "cache_identity", None)
    if not callable(identity):
        return None
    plan = verify_buffer_plan(module)
    buffers = [
        b for b in plan.buffers
        if b.storage == "rdata" and not is_readonly_view(b)
    ]
    recipes_by_output = {out: recipe for recipe in module.constant_recipes for out in recipe.outputs}
    checkpoint_keys: set[str] = set()
    for b in buffers:
        if not b.weight_key:
            continue
        recipe = recipes_by_output.get(b.weight_key)
        if recipe is None:
            checkpoint_keys.add(b.weight_key)
        else:
            checkpoint_keys.update(
                str(node.attrs["key"])
                for node in recipe.nodes
                if node.op == "builtin.weight"
            )
    ckpt_id = identity(checkpoint_keys)
    if not ckpt_id:
        return None
    payload = {
        "schema": RDATA_PACKED_INDEX_SCHEMA,
        "target": K3_TARGET,
        "checkpoint": ckpt_id,
        "segment_nbytes": plan.rdata_bytes,
        "alignment": plan.alignment,
        "buffers": [
            (b.id, b.weight_key, b.offset, b.nbytes, data_type_to_data(b.dtype), list(b.shape))
            for b in buffers
        ],
        "recipes": sorted((r.fingerprint, list(r.outputs)) for r in module.constant_recipes),
        "compact": sorted(compact_keys),
        "unused": sorted(unused_keys),
        "q8_bf16": os.environ.get("FLAGMEGA_K3_Q8_BF16_PANELS") == "1",
        "q8_router": os.environ.get("FLAGMEGA_K3_Q8_ROUTER_PANEL") == "1",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def pack_k3_rdata(
    module: IRModule,
    checkpoint: Any,
    output_dir: str | Path,
    *,
    bucket_descriptors: Sequence[Mapping[str, object]] = (),
    cache_dir: str | Path | None = None,
) -> dict[str, object]:
    """Pack all K3 readonly tensors and hardware panels into ``assets/rdata.bin``."""
    verify_module(module)
    plan = verify_buffer_plan(module)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    compact_keys, unused_keys = _collect_bucket_flags(bucket_descriptors)

    key = _cache_key(module, checkpoint, compact_keys, unused_keys) if cache_dir is not None else None
    if key is not None and cache_dir is not None:
        cached_dir = Path(cache_dir) / "spacemit-k3" / key
        cached_index_path = cached_dir / "rdata.index.json"
        cached_image_path = cached_dir / "rdata.bin"
        if cached_index_path.is_file() and cached_image_path.is_file():
            try:
                cached = json.loads(cached_index_path.read_text(encoding="utf-8"))
                verify_k3_rdata(cached_dir, cached, module, verify_payload=False)
                if cached_image_path.stat().st_size == cached["nbytes"]:
                    clone_file(cached_image_path, destination / "rdata.bin")
                    write_json_atomic(destination / "rdata.index.json", cached)
                    return cached
            except Exception:
                pass

    index = _pack_k3_rdata_uncached(module, checkpoint, destination, plan, compact_keys, unused_keys)
    if key is not None and cache_dir is not None:
        cached_dir = Path(cache_dir) / "spacemit-k3" / key
        cached_dir.mkdir(parents=True, exist_ok=True)
        with suppress(OSError):
            clone_file(destination / "rdata.bin", cached_dir / "rdata.bin")
            write_json_atomic(cached_dir / "rdata.index.json", index)
    return index


def _pack_k3_rdata_uncached(
    module: IRModule,
    checkpoint: Any,
    destination: Path,
    plan: Any,
    compact_keys: set[str],
    unused_keys: set[str],
) -> dict[str, object]:
    recipes = {output: recipe for recipe in module.constant_recipes for output in recipe.outputs}
    image_path = destination / "rdata.bin"
    temporary_image = destination / f".rdata.bin.{os.getpid()}.tmp"
    entries: list[dict[str, object]] = []
    # Cache materialized recipes that produce multiple outputs.
    materialized_cache: dict[str, np.ndarray] = {}

    try:
        with temporary_image.open("wb") as stream:
            writer = _PackedImageWriter(stream)
            for buffer in plan.buffers:
                if buffer.storage != "rdata" or is_readonly_view(buffer):
                    continue
                if (
                    buffer.fused_weight_keys
                    or buffer.distributed_storage_kind is DistributedBufferStorageKind.COMPACT_PER_CHIP
                ):
                    raise ArtifactError(
                        f"SpacemiT K3 packed rdata does not support fused or chip-sharded buffer {buffer.id!r}."
                    )
                key = str(buffer.weight_key)
                shape = [int(d) for d in buffer.shape]
                dtype_data = data_type_to_data(buffer.dtype)
                base_entry: dict[str, object] = {
                    "buffer": buffer.id,
                    "key": key,
                    "dtype": dtype_data,
                    "shape": shape,
                    "logical_offset": int(buffer.offset),
                    "logical_nbytes": int(buffer.nbytes),
                    "unused": False,
                    "compact_bf16": False,
                    "data_offset": None,
                    "data_nbytes": 0,
                    "panel_kind": "none",
                    "panel_offset": None,
                    "panel_nbytes": 0,
                }
                if key in unused_keys:
                    base_entry["unused"] = True
                    entries.append(base_entry)
                    continue

                raw_bytes, encoding, compact_bf16 = _load_buffer_bytes(
                    module, checkpoint, buffer, key, recipes, compact_keys, materialized_cache,
                )
                base_entry["compact_bf16"] = compact_bf16
                _write_packed_entry(writer, base_entry, raw_bytes, encoding, shape, key)
                entries.append(base_entry)
            writer.align(PANEL_ALIGNMENT)
            stream.flush()
            os.fsync(stream.fileno())
            image_nbytes = writer.position
            image_sha256 = writer.hexdigest()
        os.replace(temporary_image, image_path)
    except BaseException:
        with suppress(OSError):
            temporary_image.unlink(missing_ok=True)
        raise

    entries.sort(key=lambda item: (int(item["logical_offset"]), str(item["buffer"])))
    index: dict[str, object] = {
        "schema": RDATA_PACKED_INDEX_SCHEMA,
        "target": K3_TARGET,
        "image": image_path.name,
        "digest_kind": "sha256",
        "nbytes": image_nbytes,
        "segment_nbytes": int(plan.rdata_bytes),
        "chip_count": 1,
        "alignment": int(plan.alignment),
        "sha256": image_sha256,
        "entries": entries,
    }
    index["index_sha256"] = _index_digest(index)
    verify_k3_rdata(destination, index, module, verify_payload=False)
    write_json_atomic(destination / "rdata.index.json", index)
    return index


def _load_buffer_bytes(
    module: IRModule,
    checkpoint: Any,
    buffer: Any,
    key: str,
    recipes: Mapping[str, Any],
    compact_keys: set[str],
    materialized_cache: dict[str, np.ndarray],
) -> tuple[np.ndarray, str, bool]:
    recipe = recipes.get(key)
    if recipe is not None:
        source_key = _checkpoint_storage_key(module, key)
        if source_key is not None:
            raw, enc = _read_raw_bytes(checkpoint, source_key)
            return raw, enc, False
        if key in compact_keys:
            bf16_key = _compact_bf16_source_key(module, key)
            if bf16_key is not None:
                raw, enc = _read_raw_bytes(checkpoint, bf16_key)
                if enc == "BF16" and raw.nbytes * 2 == int(buffer.nbytes):
                    return raw, "BF16", True
        if key not in materialized_cache:
            values = materialize_numpy_recipe(module, recipe, checkpoint)
            for out_key, arr in zip(recipe.outputs, values, strict=True):
                materialized_cache[out_key] = np.ascontiguousarray(arr)
        arr = materialized_cache.pop(key)
        enc = _DTYPE_TO_ENCODING.get(buffer.dtype.value, "")
        return arr.view(np.uint8).reshape(-1), enc, False
    raw, enc = _read_raw_bytes(checkpoint, key)
    return raw, enc, False


def _write_packed_entry(
    writer: _PackedImageWriter,
    entry: dict[str, object],
    raw_bytes: np.ndarray,
    encoding: str,
    shape: list[int],
    key: str,
) -> None:
    is_emb = "token_embd" in key
    if not is_emb and encoding == "Q4_K" and len(shape) in (2, 3):
        experts = shape[0] if len(shape) == 3 else 1
        rows, stride = shape[-2], shape[-1]
        if stride > 0 and stride % Q4_BLOCK_BYTES == 0:
            packed = pack_q4_v2(raw_bytes, experts, rows, stride // Q4_BLOCK_BYTES)
            off, nbytes = writer.write(packed)
            entry.update(data_offset=off, data_nbytes=nbytes, panel_kind="q4_panel_v2",
                         panel_offset=off, panel_nbytes=nbytes)
            return

    if not is_emb and encoding == "Q8_0" and len(shape) == 2:
        rows, stride = shape[0], shape[1]
        if stride > 0 and stride % Q8_BLOCK_BYTES == 0:
            packed, has_tail = pack_q8_v2(raw_bytes, rows, stride // Q8_BLOCK_BYTES)
            off, nbytes = writer.write(packed)
            entry.update(
                data_offset=off,
                data_nbytes=nbytes,
                panel_kind="q8_panel_v2_tail" if has_tail else "q8_panel_v2",
                panel_offset=off,
                panel_nbytes=nbytes,
            )
            return

    if not is_emb and encoding == "BF16" and len(shape) == 2:
        rows, width = shape[0], shape[1]
        u16 = raw_bytes.view(np.uint16)
        data_off, data_nbytes = writer.write(raw_bytes)
        entry.update(data_offset=data_off, data_nbytes=data_nbytes)
        ime2 = pack_bf16_ime2(u16, width, rows)
        if dense_q8_panel_enabled("BF16", rows, width):
            q8_result = pack_dense_q8(u16, "BF16", rows, width)
            if q8_result is not None:
                q8_packed, has_tail = q8_result
                if ime2 is not None:
                    ime2_bytes, out_scale = ime2
                    panel_off, panel_nbytes = writer.write(ime2_bytes)
                    q8_off, q8_nbytes = writer.write(q8_packed)
                    entry.update(
                        panel_kind="bf16_ime2_dual_q8",
                        panel_offset=panel_off,
                        panel_nbytes=panel_nbytes,
                        panel_scale=out_scale,
                        q8_panel_offset=q8_off,
                        q8_panel_nbytes=q8_nbytes,
                        q8_compact_tail=has_tail,
                    )
                    return
                q8_off, q8_nbytes = writer.write(q8_packed)
                entry.update(
                    panel_kind="dense_q8_tail" if has_tail else "dense_q8",
                    panel_offset=q8_off,
                    panel_nbytes=q8_nbytes,
                )
                return
        if ime2 is not None:
            ime2_bytes, out_scale = ime2
            panel_off, panel_nbytes = writer.write(ime2_bytes)
            entry.update(
                panel_kind="bf16_ime2",
                panel_offset=panel_off,
                panel_nbytes=panel_nbytes,
                panel_scale=out_scale,
            )
            return
        bf16_packed, is_outer = pack_bf16_panel_v2(u16, width, rows)
        panel_off, panel_nbytes = writer.write(bf16_packed)
        entry.update(
            panel_kind="bf16_outer" if is_outer else "bf16_panel_v2",
            panel_offset=panel_off,
            panel_nbytes=panel_nbytes,
        )
        return

    if not is_emb and encoding == "F32" and len(shape) == 2 and router_shape(shape[1], shape[0]):
        rows, width = shape[0], shape[1]
        f32 = raw_bytes.view(np.float32)
        data_off, data_nbytes = writer.write(raw_bytes)
        entry.update(data_offset=data_off, data_nbytes=data_nbytes)
        if dense_q8_panel_enabled("F32", rows, width):
            q8_result = pack_dense_q8(f32, "F32", rows, width)
            if q8_result is not None:
                q8_packed, has_tail = q8_result
                panel_off, panel_nbytes = writer.write(q8_packed)
                entry.update(
                    panel_kind="dense_q8_tail" if has_tail else "dense_q8",
                    panel_offset=panel_off,
                    panel_nbytes=panel_nbytes,
                )
                return
        f32_packed = pack_f32_panel(f32, width, rows)
        panel_off, panel_nbytes = writer.write(f32_packed)
        entry.update(panel_kind="f32_panel", panel_offset=panel_off, panel_nbytes=panel_nbytes)
        return

    if not is_emb and encoding == "F32" and len(shape) == 3 and shape[0] % 8 == 0 and shape[1] == 1 and shape[2] == 4:
        data_off, data_nbytes = writer.write(raw_bytes)
        conv_packed = pack_gdn_conv(raw_bytes.view(np.float32), shape[0])
        panel_off, panel_nbytes = writer.write(conv_packed)
        entry.update(
            data_offset=data_off,
            data_nbytes=data_nbytes,
            panel_kind="gdn_conv",
            panel_offset=panel_off,
            panel_nbytes=panel_nbytes,
        )
        return

    data_off, data_nbytes = writer.write(raw_bytes)
    entry.update(data_offset=data_off, data_nbytes=data_nbytes)


# ---------------------------------------------------------------------------
# Verifier


def _verify_packed_entries(entries: list[object], nbytes: int, segment_nbytes: int) -> None:
    seen_offsets: set[int] = set()
    used_ranges: list[tuple[int, int]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ArtifactError("Invalid packed rdata entry.")
        logical_offset = entry.get("logical_offset")
        logical_nbytes = entry.get("logical_nbytes")
        panel_kind = entry.get("panel_kind")
        if (
            type(logical_offset) is not int or logical_offset < 0 or logical_offset in seen_offsets
            or type(logical_nbytes) is not int or logical_nbytes <= 0
            or logical_offset + logical_nbytes > segment_nbytes
            or panel_kind not in _VALID_PANEL_KINDS
        ):
            raise ArtifactError(f"Invalid packed rdata logical span for {entry.get('buffer')!r}.")
        seen_offsets.add(logical_offset)
        if entry.get("unused") is True:
            if entry.get("data_offset") is not None or entry.get("panel_offset") is not None:
                raise ArtifactError(f"Unused rdata entry {entry.get('buffer')!r} must not map image bytes.")
            continue
        _collect_physical_ranges(entry, nbytes, used_ranges)

    used_ranges.sort()
    for (_, prev_end), (cur_start, _) in zip(used_ranges, used_ranges[1:], strict=False):
        if cur_start < prev_end:
            raise ArtifactError("Packed rdata physical ranges overlap.")


def _collect_physical_ranges(entry: Mapping[str, object], nbytes: int, used_ranges: list[tuple[int, int]]) -> None:
    for off_key, size_key in (
        ("data_offset", "data_nbytes"),
        ("panel_offset", "panel_nbytes"),
        ("q8_panel_offset", "q8_panel_nbytes"),
    ):
        off = entry.get(off_key)
        size = entry.get(size_key, 0)
        if off is None:
            if size != 0:
                raise ArtifactError(f"Missing {off_key} with nonzero {size_key}.")
            continue
        if (
            type(off) is not int or type(size) is not int
            or off < 0 or size <= 0 or off % PANEL_ALIGNMENT or off + size > nbytes
        ):
            raise ArtifactError(f"Out-of-bounds or unaligned physical span {off_key} in {entry.get('buffer')!r}.")
        if not (off_key == "panel_offset" and off == entry.get("data_offset")):
            used_ranges.append((off, off + size))


def _verify_packed_module_contract(
    module: IRModule, entries: list[object], segment_nbytes: int, alignment: int,
) -> None:
    plan = verify_buffer_plan(module)
    if segment_nbytes != plan.rdata_bytes or alignment != plan.alignment:
        raise ArtifactError("Packed rdata segment size or alignment differs from the module buffer plan.")
    expected = {b.id: b for b in plan.buffers if b.storage == "rdata" and not is_readonly_view(b)}
    actual = {str(e["buffer"]): e for e in entries if isinstance(e, Mapping)}
    if set(actual) != set(expected):
        raise ArtifactError("Packed rdata entries do not exactly cover the module readonly buffers.")
    for buf_id, buf in expected.items():
        e = actual[buf_id]
        if (
            e.get("key") != buf.weight_key
            or e.get("dtype") != data_type_to_data(buf.dtype)
            or e.get("shape") != list(buf.shape)
            or e.get("logical_offset") != buf.offset
            or e.get("logical_nbytes") != buf.nbytes
        ):
            raise ArtifactError(f"Packed rdata entry {buf_id!r} differs from buffer plan.")


def verify_k3_rdata(
    output_dir: str | Path,
    index: Mapping[str, object],
    module: IRModule | None,
    *,
    verify_payload: bool = True,
) -> dict[str, object]:
    """Verify a compile-time packed SpacemiT K3 ``rdata.index.json`` and ``rdata.bin``."""
    if index.get("schema") != RDATA_PACKED_INDEX_SCHEMA or index.get("target") != K3_TARGET:
        raise ArtifactError("Invalid SpacemiT K3 packed rdata schema or target.")
    if index.get("image") != "rdata.bin" or index.get("digest_kind") != "sha256":
        raise ArtifactError("SpacemiT K3 packed rdata requires image='rdata.bin' with sha256 digest.")
    nbytes = index.get("nbytes")
    segment_nbytes = index.get("segment_nbytes")
    alignment = index.get("alignment")
    if (
        type(nbytes) is not int or nbytes < 0
        or type(segment_nbytes) is not int or segment_nbytes < 0
        or type(alignment) is not int or alignment <= 0 or (alignment & (alignment - 1))
        or index.get("chip_count") != 1
    ):
        raise ArtifactError("Invalid SpacemiT K3 packed rdata dimensions or alignment.")
    if index.get("index_sha256") != _index_digest(index):
        raise ArtifactError("SpacemiT K3 packed rdata metadata digest mismatch.")
    entries = index.get("entries")
    if not isinstance(entries, list):
        raise ArtifactError("SpacemiT K3 packed rdata entries must be a list.")
    _verify_packed_entries(entries, nbytes, segment_nbytes)
    if module is not None:
        _verify_packed_module_contract(module, entries, segment_nbytes, alignment)
    if verify_payload:
        image_path = Path(output_dir) / "rdata.bin"
        if not image_path.is_file() or image_path.stat().st_size != nbytes:
            raise ArtifactError("Packed rdata.bin file is missing or has unexpected size.")
        if hash_file(image_path) != index.get("sha256"):
            raise ArtifactError("Packed rdata.bin SHA-256 mismatch.")
    return dict(index)
