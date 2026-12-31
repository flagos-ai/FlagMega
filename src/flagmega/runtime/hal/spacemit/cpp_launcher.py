# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SpacemiT K3 native shared-library launcher and huge-page readonly rdata loader."""

from __future__ import annotations

import ctypes
import os
import sys
import weakref
from pathlib import Path

from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.hal.host import current_host_hal

_SHARED_POOL_REQUEST = (1 << 64) - 1
_HUGE_PAGE_MIN_BYTES = 2 * 1024 * 1024
_READONLY_CHUNK_BYTES = 64 * 1024 * 1024
_PYBUF_WRITE = 0x200
_SHARED_POOL_PTR: int = 0
_SHARED_POOL_OWNER: object | None = None
_RESOLVE_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64)
_SCALAR_CTYPES = {
    "bool": ctypes.c_bool,
    "int32": ctypes.c_int32,
    "int64": ctypes.c_int64,
    "uint8": ctypes.c_uint8,
    "float32": ctypes.c_float,
    "float64": ctypes.c_double,
}


class _LaunchContext(ctypes.Structure):
    _fields_ = [
        ("user", ctypes.c_void_p),
        ("resolve", _RESOLVE_CALLBACK),
        ("spans", ctypes.c_void_p),
        ("ordinal", ctypes.c_size_t),
    ]


def _register_shared_pool(library: ctypes.CDLL) -> None:
    global _SHARED_POOL_PTR, _SHARED_POOL_OWNER
    if _SHARED_POOL_PTR:
        return
    pool_fn = getattr(library, "flagmega_k3_shared_pool", None)
    if pool_fn is None:
        return
    pool_fn.argtypes = []
    pool_fn.restype = ctypes.c_void_p
    ptr = pool_fn()
    if ptr:
        _SHARED_POOL_PTR = int(ptr)
        # Keep the owning shared library alive for the lifetime of the shared pool pointer.
        _SHARED_POOL_OWNER = library


def _advise_huge_pages(address: int, nbytes: int, *, collapse: bool = False) -> None:
    if not address or nbytes < _HUGE_PAGE_MIN_BYTES:
        return
    try:
        host_hal = current_host_hal()
        page_size = host_hal.page_size()
        aligned_start = address & ~(page_size - 1)
        aligned_end = (address + nbytes + page_size - 1) & ~(page_size - 1)
        aligned_len = aligned_end - aligned_start
        host_hal.advise_memory(aligned_start, aligned_len, "HUGEPAGE")
        if collapse:
            host_hal.advise_memory(aligned_start, aligned_len, "COLLAPSE")
    except (OSError, AttributeError):
        return


def _munmap_region(address: int, nbytes: int) -> None:
    try:
        if address and nbytes:
            current_host_hal().unmap_raw(address, nbytes)
    except (OSError, AttributeError):
        return


def load_anon_hugepage_readonly(torch, path: Path, *, offset: int, nbytes: int, device):
    """Stream rdata into a 2 MiB-aligned anonymous THP mapping and evict file page cache."""
    if not (
        sys.platform == "linux"
        and torch.device(device).type == "cpu"
        and nbytes >= _HUGE_PAGE_MIN_BYTES
        and os.environ.get("FLAGMEGA_K3_MMAP_RDATA") != "1"
    ):
        return None
    host_hal = current_host_hal()
    aligned = host_hal.alloc_aligned_huge_pages(nbytes, alignment=_HUGE_PAGE_MIN_BYTES)
    if not aligned:
        return None

    fd = os.open(path, os.O_RDONLY)

    def _read_chunk(pos: int) -> None:
        chunk = min(_READONLY_CHUNK_BYTES, nbytes - pos)
        done = 0
        while done < chunk:
            read_n = host_hal.pread_into(fd, aligned + pos + done, chunk - done, offset + pos + done)
            if read_n < 0:
                err = ctypes.get_errno()
                if err == 4:  # EINTR
                    continue
                raise OSError(err, os.strerror(err))
            if read_n == 0:
                raise ArtifactError(f"Short read while loading SpacemiT K3 rdata image {path}.")
            done += read_n
        host_hal.advise_file(fd, offset + pos, chunk, "DONTNEED")

    try:
        host_hal.advise_file(fd, 0, 0, "DONTNEED")
        for pos in range(0, nbytes, _READONLY_CHUNK_BYTES):
            _read_chunk(pos)
    except BaseException:
        _munmap_region(aligned, nbytes)
        raise
    finally:
        os.close(fd)

    memview_fn = ctypes.pythonapi.PyMemoryView_FromMemory
    memview_fn.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int]
    memview_fn.restype = ctypes.py_object
    view = memview_fn(ctypes.c_void_p(aligned), ctypes.c_ssize_t(nbytes), _PYBUF_WRITE)
    tensor = torch.frombuffer(view, dtype=torch.uint8)
    weakref.finalize(tensor, _munmap_region, aligned, nbytes)
    return tensor


def _tensor_pointer(value: object) -> int:
    pointer = getattr(value, "data_ptr", None)
    if pointer is None:
        raise RuntimeContractError(
            f"SpacemiT K3 launch argument must be a CPU tensor; got {type(value).__name__}."
        )
    return int(pointer())


class SpacemitK3CppLauncher:
    """K3 platform context, huge-page advice, and reusable arg-buffer submission over ABI v3."""

    def __init__(self, runtime) -> None:
        self._runtime = runtime
        self._resolve_cb = None
        self._launch_context: _LaunchContext | None = None
        self._k3_resource_report: dict[str, object] | None = None
        self._hugepage_advised: set[tuple[int, int]] = set()
        self._arg_buffer = None
        self._pool_count: int = 0

    @property
    def resource_report(self):
        return self._k3_resource_report

    def _advise_tensor_huge_pages(self, value: object, *, collapse: bool = False) -> None:
        pointer = getattr(value, "data_ptr", None)
        numel = getattr(value, "numel", None)
        elem_size = getattr(value, "element_size", None)
        if pointer is None or numel is None or elem_size is None:
            return
        nbytes = int(numel()) * int(elem_size())
        if nbytes < _HUGE_PAGE_MIN_BYTES:
            return
        address = int(pointer())
        key = (address, nbytes)
        if key not in self._hugepage_advised:
            _advise_huge_pages(address, nbytes, collapse=collapse)
            self._hugepage_advised.add(key)

    def _build_launch_context(self) -> _LaunchContext:
        runtime = self._runtime
        rdata_base = 0
        rdata_nbytes = 0
        for pool in runtime.runtime_binding["pools"]:
            tensor = runtime._pool_values[str(pool["name"])]
            is_rdata = str(pool["storage"]) == "rdata"
            self._advise_tensor_huge_pages(tensor, collapse=not is_rdata)
            if is_rdata:
                rdata_base = int(tensor.data_ptr())
                rdata_nbytes = int(tensor.numel() * tensor.element_size())

        def _resolve(_user, offset: int) -> int:
            if offset == _SHARED_POOL_REQUEST:
                return _SHARED_POOL_PTR
            if offset >= rdata_nbytes:
                return 0
            return rdata_base + offset

        callback = _RESOLVE_CALLBACK(_resolve)
        context = _LaunchContext(None, callback, None, 0)
        self._resolve_cb = callback
        self._launch_context = context
        return context

    def prepare(self, external_arguments: tuple[object, ...]) -> None:
        runtime = self._runtime
        runtime._validate_external_arguments(external_arguments)
        admission = runtime.codegen.get("launch_admission")
        if admission != "native-k3/v1":
            raise ArtifactError(f"Unsupported SpacemiT K3 launch admission {admission!r}.")
        library = runtime._cpp_library()
        _register_shared_pool(library._library)
        self._build_launch_context()
        for value in external_arguments:
            self._advise_tensor_huge_pages(value, collapse=True)
        pools = runtime.runtime_binding["pools"]
        total_args = len(runtime.external_arguments) + len(pools)
        self._arg_buffer = (ctypes.c_void_p * total_args)() if total_args else None
        self._pool_count = len(pools)
        if self._arg_buffer is not None:
            pool_offset = len(runtime.external_arguments)
            for idx, pool in enumerate(pools):
                tensor = runtime._pool_values[str(pool["name"])]
                self._arg_buffer[pool_offset + idx] = _tensor_pointer(tensor)
        self._k3_resource_report = {
            "target": str(runtime.manifest.get("target") or ""),
            "device": runtime._device,
            "library": str(runtime.codegen.get("library") or ""),
            "abi_version": library.abi_version,
            "arguments": library.argument_count,
        }

    def launch(self, external_arguments: tuple[object, ...], *, stream=None) -> None:
        del stream
        runtime = self._runtime
        dims = runtime._validate_external_arguments(external_arguments)
        arg_buffer = self._arg_buffer
        keepalive: list[object] = []
        if arg_buffer is not None:
            for idx, (descriptor, value) in enumerate(
                zip(runtime.external_arguments, external_arguments, strict=True)
            ):
                if descriptor.get("runtime_value_kind") == "scalar":
                    scalar_dtype = str(descriptor["scalar_dtype"])
                    ctype = _SCALAR_CTYPES.get(scalar_dtype)
                    if ctype is None:
                        raise ArtifactError(f"Unsupported SpacemiT K3 scalar dtype {scalar_dtype!r}.")
                    cell = ctype(value)
                    keepalive.append(cell)
                    arg_buffer[idx] = ctypes.addressof(cell)
                else:
                    arg_buffer[idx] = _tensor_pointer(value)
        runtime_dim_values = tuple(int(dims[symbol]) for symbol in runtime._runtime_dim_names)
        context = self._launch_context
        if context is None:
            context = self._build_launch_context()
        runtime._cpp_library().launch_raw(
            arg_buffer,
            runtime_dims=runtime_dim_values,
            platform_ctx=ctypes.addressof(context),
        )

    def release(self) -> None:
        self._resolve_cb = None
        self._launch_context = None
        self._k3_resource_report = None
        self._hugepage_advised.clear()
        self._arg_buffer = None
        self._pool_count = 0
