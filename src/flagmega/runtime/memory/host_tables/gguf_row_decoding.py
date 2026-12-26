# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read and decode GGUF host table rows."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

from flagmega.errors import ImporterError

if sys.platform == "win32":
    class _Win32MemoryRangeEntry(ctypes.Structure):
        _fields_ = [("VirtualAddress", ctypes.c_void_p), ("NumberOfBytes", ctypes.c_size_t)]

    try:
        _K32 = ctypes.windll.kernel32
        _K32.GetCurrentProcess.restype = ctypes.c_void_p
        _K32.PrefetchVirtualMemory.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(_Win32MemoryRangeEntry),
            ctypes.c_ulong,
        ]
        _K32.PrefetchVirtualMemory.restype = ctypes.c_int
        _WIN32_HPROC = _K32.GetCurrentProcess()
        _WIN32_PREFETCH = _K32.PrefetchVirtualMemory
    except Exception:
        _WIN32_HPROC = None
        _WIN32_PREFETCH = None
else:
    _WIN32_HPROC = None
    _WIN32_PREFETCH = None



def _win32_prefetch_rows(base_addr: int, idx: np.ndarray, row_nbytes: int) -> None:
    """Batch-issue concurrent NVMe page faults for mmap rows via Win32 PrefetchVirtualMemory."""
    if _WIN32_PREFETCH is None or idx.size < 2:
        return
    # Issue in batches up to 512 entries to keep stack/array allocations tiny.
    n = int(idx.size)
    row_nb = int(row_nbytes)
    for start in range(0, n, 512):
        chunk = idx[start : start + 512]
        m = int(chunk.size)
        arr = (_Win32MemoryRangeEntry * m)()
        for j, r in enumerate(chunk.tolist()):
            arr[j].VirtualAddress = base_addr + r * row_nb
            arr[j].NumberOfBytes = row_nb
        _WIN32_PREFETCH(_WIN32_HPROC, m, arr, 0)

def dequantize_q5_0_bytes(raw: bytes, num_rows: int, row_dim: int) -> np.ndarray:
    """Vectorized bit-exact Q5_0 dequantization matching ggml dequantize_row_q5_0."""
    if row_dim % 32 != 0:
        raise ValueError(f"Q5_0 row_dim must be a multiple of 32, got {row_dim}.")
    nb = row_dim // 32
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(num_rows * nb, 22)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)  # (N, 1)
    qh = blocks[:, 2:6].copy().view(np.uint32)  # (N, 1)
    qs = blocks[:, 6:22]  # (N, 16)
    shifts_lo = np.arange(16, dtype=np.uint32)[None, :]
    shifts_hi = shifts_lo + 16
    xh0 = (((qh >> shifts_lo) & np.uint32(1)) << np.uint32(4)).astype(np.int32)
    xh1 = (((qh >> shifts_hi) & np.uint32(1)) << np.uint32(4)).astype(np.int32)
    x0 = ((qs & np.uint8(0x0F)).astype(np.int32) | xh0) - 16
    x1 = ((qs >> np.uint8(4)).astype(np.int32) | xh1) - 16
    out = np.empty((num_rows * nb, 32), dtype=np.float32)
    out[:, :16] = x0.astype(np.float32) * d
    out[:, 16:] = x1.astype(np.float32) * d
    return out.reshape(num_rows, row_dim)

def dequantize_q8_0_bytes(raw: bytes, num_rows: int, row_dim: int) -> np.ndarray:
    """Vectorized bit-exact Q8_0 dequantization."""
    if row_dim % 32 != 0:
        raise ValueError(f"Q8_0 row_dim must be a multiple of 32, got {row_dim}.")
    nb = row_dim // 32
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(num_rows * nb, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:34].view(np.int8).astype(np.float32)
    return (qs * d).reshape(num_rows, row_dim)

def dequantize_q4_k_bytes(raw: bytes, num_rows: int, row_dim: int) -> np.ndarray:
    """Vectorized bit-exact Q4_K dequantization matching ggml dequantize_row_q4_K."""
    if row_dim % 256 != 0:
        raise ValueError(f"Q4_K row_dim must be a multiple of 256, got {row_dim}.")
    nb = row_dim // 256
    n = num_rows * nb
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n, 144)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)       # (n, 1)
    dmin = blocks[:, 2:4].copy().view(np.float16).astype(np.float32)    # (n, 1)
    sc = blocks[:, 4:16]                                                # (n, 12)
    qs = blocks[:, 16:144]                                              # (n, 128)
    scales = np.empty((n, 8), dtype=np.uint8)
    mins = np.empty((n, 8), dtype=np.uint8)
    scales[:, 0:4] = sc[:, 0:4] & np.uint8(63)
    mins[:, 0:4] = sc[:, 4:8] & np.uint8(63)
    scales[:, 4:8] = (sc[:, 8:12] & np.uint8(0x0F)) | ((sc[:, 0:4] >> np.uint8(6)) << np.uint8(4))
    mins[:, 4:8] = (sc[:, 8:12] >> np.uint8(4)) | ((sc[:, 4:8] >> np.uint8(6)) << np.uint8(4))
    d1 = d * scales.astype(np.float32)        # (n, 8)
    m1 = dmin * mins.astype(np.float32)       # (n, 8)
    out = np.empty((n, 8, 32), dtype=np.float32)
    for j in range(4):
        q = qs[:, j * 32:(j + 1) * 32]
        lo = (q & np.uint8(0x0F)).astype(np.float32)
        hi = (q >> np.uint8(4)).astype(np.float32)
        out[:, 2 * j, :] = d1[:, 2 * j:2 * j + 1] * lo - m1[:, 2 * j:2 * j + 1]
        out[:, 2 * j + 1, :] = d1[:, 2 * j + 1:2 * j + 2] * hi - m1[:, 2 * j + 1:2 * j + 2]
    return out.reshape(num_rows, row_dim)

def _row_bytes(quant_type: str, row_dim: int) -> int:
    if quant_type == "Q5_0":
        return (row_dim // 32) * 22
    if quant_type == "Q8_0":
        return (row_dim // 32) * 34
    if quant_type == "Q4_K":
        return (row_dim // 256) * 144
    if quant_type in ("F16", "BF16"):
        return row_dim * 2
    if quant_type == "F32":
        return row_dim * 4
    raise ImporterError(f"Unsupported PLE table storage type {quant_type!r}.")

_DEQUANT_DLL = None

_DEQUANT_DLL_TRIED = False

def _load_dequant_dll():
    global _DEQUANT_DLL, _DEQUANT_DLL_TRIED
    if _DEQUANT_DLL_TRIED:
        return _DEQUANT_DLL
    _DEQUANT_DLL_TRIED = True
    if os.environ.get("FLAGMEGA_NATIVE_DEQUANT", "1") == "0":
        return None
    candidates: list[Path] = []
    env_head = os.environ.get("FLAGMEGA_HEXAGON_HOST_HEAD_LIBRARY")
    if env_head:
        candidates.append(Path(env_head))
    env_host = os.environ.get("FLAGMEGA_HEXAGON_HOST_LIBRARY")
    if env_host:
        candidates.append(Path(env_host).parent / "flagmega_host_head.dll")
    for cand in candidates:
        if cand.is_file():
            try:
                dll = ctypes.CDLL(str(cand), winmode=0) if os.name == "nt" else ctypes.CDLL(str(cand))
                for fn_name in ("flagmega_dequant_q5_0_raw", "flagmega_dequant_q8_0_raw", "flagmega_dequant_q4_k_raw"):
                    fn = getattr(dll, fn_name, None)
                    if fn is not None:
                        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
                        fn.restype = None
                _DEQUANT_DLL = dll
                return dll
            except Exception:
                pass
    return None

def _system_ram_gb() -> float:
    if sys.platform == "win32":
        class _MEMSTAT(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        try:
            st = _MEMSTAT()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return float(st.ullTotalPhys) / float(1 << 30)
        except Exception:
            pass
    return 0.0

def _dequantize_rows(raw: bytes | np.ndarray, num_rows: int, row_dim: int, quant_type: str) -> np.ndarray:
    dll = _load_dequant_dll()
    if dll is not None and quant_type in ("Q5_0", "Q8_0", "Q4_K"):
        fn_name = {
            "Q5_0": "flagmega_dequant_q5_0_raw",
            "Q8_0": "flagmega_dequant_q8_0_raw",
            "Q4_K": "flagmega_dequant_q4_k_raw",
        }[quant_type]
        fn = getattr(dll, fn_name, None)
        if fn is not None:
            buf = raw if isinstance(raw, np.ndarray) else np.frombuffer(raw, dtype=np.uint8)
            if not buf.flags.c_contiguous:
                buf = np.ascontiguousarray(buf)
            out = np.empty((num_rows, row_dim), dtype=np.float32)
            fn(int(buf.ctypes.data), int(num_rows), int(row_dim), int(out.ctypes.data))
            return out
    if isinstance(raw, np.ndarray):
        raw = raw.tobytes()
    if quant_type == "Q5_0":
        return dequantize_q5_0_bytes(raw, num_rows, row_dim)
    if quant_type == "Q8_0":
        return dequantize_q8_0_bytes(raw, num_rows, row_dim)
    if quant_type == "Q4_K":
        return dequantize_q4_k_bytes(raw, num_rows, row_dim)
    if quant_type == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(num_rows, row_dim)
    if quant_type == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        return (u16 << 16).view(np.float32).reshape(num_rows, row_dim)
    if quant_type == "F32":
        return np.frombuffer(raw, dtype=np.float32).copy().reshape(num_rows, row_dim)
    raise ImporterError(f"Unsupported PLE table storage type {quant_type!r}.")
