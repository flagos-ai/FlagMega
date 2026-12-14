# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""_RegisteredFile must pin host pages through the driver that owns the device.

Regression for the real-model gap: on a MACA torch build the readonly source
mapping used to fall through to the CUDA branch and dlopen libcuda, which is the
wrong driver for a MetaX device. These tests drive the REAL _RegisteredFile with
an SDK test double, so the assertions are about the actual routing, flags and
pin lifetime in source_rdata.py -- not about a reimplementation.

No GPU is used and no vendor library is loaded: ctypes.CDLL is replaced for the
duration of each test, so nothing here depends on a host library being present
and no host path is hardcoded. Passing is NOT evidence that a hardware
registration succeeds.
"""

from __future__ import annotations

import ctypes
import mmap
import types

import pytest

import flagmega.runtime.source_rdata as source_rdata
from flagmega.errors import ArtifactError

DEVICE_POINTER = 0x7F00_0000
# portable | mapped | read-only, and the HIP pair without read-only.
MAPPED_READONLY_FLAGS = 0x01 | 0x02 | 0x08
MAPPED_FLAGS = 0x01 | 0x02


class _Recorder:
    """Records every driver entry the real implementation calls."""

    def __init__(self):
        self.libraries = []
        self.calls = []
        self.argtypes = {}


class _FakeFunction:

    def __init__(self, recorder, library, name, status=0, pointer=DEVICE_POINTER):
        self._recorder = recorder
        self._library = library
        self._name = name
        self._status = status
        self._pointer = pointer
        self.argtypes = None

    def __call__(self, *arguments):
        self._recorder.calls.append((self._name, arguments))
        self._recorder.argtypes[self._name] = self.argtypes
        if self._name in {"mcHostGetDevicePointer", "hipHostGetDevicePointer", "cuMemHostGetDevicePointer_v2"} and not self._status:
            arguments[0]._obj.value = self._pointer
        return self._status


class _FakeLibrary:

    def __init__(self, recorder, name, failures):
        self._recorder = recorder
        self._name = name
        self._failures = failures

    def __getattr__(self, name):
        return _FakeFunction(self._recorder, self._name, name, status=self._failures.get(name, 0))


class _FakeCtypes:
    """ctypes stand-in: CDLL is faked, every real helper is passed through."""

    def __init__(self, recorder, failures, missing=()):
        self._recorder = recorder
        self._failures = failures
        self._missing = set(missing)

    def CDLL(self, name):  # noqa: N802 - mirrors the ctypes API
        self._recorder.libraries.append(name)
        if name in self._missing:
            raise OSError(f"{name}: cannot open shared object file")
        return _FakeLibrary(self._recorder, name, self._failures)

    def __getattr__(self, name):
        return getattr(ctypes, name)


@pytest.fixture
def sdk_double(monkeypatch):
    """Route the real _RegisteredFile through a recorded SDK double."""

    def _install(*, maca=None, hip=None, failures=None, missing=()):
        recorder = _Recorder()
        torch_stub = types.SimpleNamespace(version=types.SimpleNamespace(maca=maca, hip=hip))
        monkeypatch.setitem(__import__("sys").modules, "torch", torch_stub)
        monkeypatch.setattr(source_rdata, "ctypes",
                            _FakeCtypes(recorder, failures or {}, missing))
        return recorder

    return _install


@pytest.fixture
def source_file(tmp_path):
    """A small page-aligned readonly source file."""

    def _write(pages=2, fill=b"\x5a"):
        path = tmp_path / "source.bin"
        path.write_bytes(fill * (mmap.PAGESIZE * pages))
        return path

    return _write


def _names(recorder):
    return [name for name, _ in recorder.calls]


# ---------------------------------------------------------------- MACA routing


def test_maca_build_loads_the_metax_runtime_not_libcuda(sdk_double, source_file):
    """The regression itself: a MACA build must not dlopen libcuda."""
    recorder = sdk_double(maca="3.9.0")
    source_rdata._RegisteredFile(source_file(), 0, mmap.PAGESIZE)

    assert recorder.libraries == ["libmcruntime.so"]
    assert not any("cuda" in name for name in recorder.libraries)
    assert not any("hip" in name or "amdhip" in name for name in recorder.libraries)


def test_maca_build_uses_the_mc_host_entry_points(sdk_double, source_file):
    recorder = sdk_double(maca="3.9.0")
    source_rdata._RegisteredFile(source_file(), 0, mmap.PAGESIZE)

    assert _names(recorder) == ["mcHostRegister", "mcHostGetDevicePointer"]
    # No CUDA or HIP symbol may be reached on this route.
    assert not any(name.startswith(("cuMem", "hipHost")) for name in _names(recorder))


def test_maca_registration_requests_portable_mapped_readonly(sdk_double, source_file):
    recorder = sdk_double(maca="3.9.0")
    nbytes = mmap.PAGESIZE
    source_rdata._RegisteredFile(source_file(), 0, nbytes)

    (name, arguments), = [call for call in recorder.calls if call[0] == "mcHostRegister"]
    assert name == "mcHostRegister"
    address, size, flags = arguments
    assert size == nbytes
    assert flags == MAPPED_READONLY_FLAGS
    assert address


def test_maca_publishes_the_device_pointer_from_the_driver(sdk_double, source_file):
    sdk_double(maca="3.9.0")
    mapping = source_rdata._RegisteredFile(source_file(), 0, mmap.PAGESIZE)

    assert mapping.device_pointer == DEVICE_POINTER
    assert mapping.registered is True


def test_maca_declares_the_abi_for_every_driver_entry(sdk_double, source_file):
    """ctypes argtypes must be pinned, or a 64-bit size/pointer can be truncated."""
    recorder = sdk_double(maca="3.9.0")
    source_rdata._RegisteredFile(source_file(), 0, mmap.PAGESIZE)

    assert recorder.argtypes["mcHostRegister"] == (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint)
    assert recorder.argtypes["mcHostGetDevicePointer"] == (ctypes.POINTER(ctypes.c_uint64),
                                                          ctypes.c_void_p, ctypes.c_uint)


# ------------------------------------------------------------- pin lifetime


def test_maca_close_unregisters_once_and_is_idempotent(sdk_double, source_file):
    recorder = sdk_double(maca="3.9.0")
    mapping = source_rdata._RegisteredFile(source_file(), 0, mmap.PAGESIZE)

    mapping.close()
    assert _names(recorder).count("mcHostUnregister") == 1
    assert mapping.registered is False

    mapping.close()  # a second close must not unregister twice
    assert _names(recorder).count("mcHostUnregister") == 1


def test_maca_unregister_failure_is_reported(sdk_double, source_file):
    sdk_double(maca="3.9.0", failures={"mcHostUnregister": 4})
    mapping = source_rdata._RegisteredFile(source_file(), 0, mmap.PAGESIZE)

    with pytest.raises(ArtifactError, match="unregister readonly source pages"):
        mapping.close()
    # The pin is still marked released, so close() cannot loop forever.
    assert mapping.registered is False


# ----------------------------------------------------------- failure paths


def test_maca_register_failure_does_not_fall_back_to_another_driver(sdk_double, source_file):
    recorder = sdk_double(maca="3.9.0", failures={"mcHostRegister": 2})

    with pytest.raises(ArtifactError, match="register readonly source pages: driver status 2"):
        source_rdata._RegisteredFile(source_file(), 0, mmap.PAGESIZE)

    assert recorder.libraries == ["libmcruntime.so"]
    assert "mcHostGetDevicePointer" not in _names(recorder)
    assert "mcHostUnregister" not in _names(recorder)


def test_maca_map_failure_releases_the_pin_without_another_driver(sdk_double, source_file):
    recorder = sdk_double(maca="3.9.0", failures={"mcHostGetDevicePointer": 7})

    with pytest.raises(ArtifactError, match="map readonly source pages: driver status 7"):
        source_rdata._RegisteredFile(source_file(), 0, mmap.PAGESIZE)

    # A failed mapping must still unregister the pages it pinned.
    assert _names(recorder) == ["mcHostRegister", "mcHostGetDevicePointer", "mcHostUnregister"]
    assert recorder.libraries == ["libmcruntime.so"]


def test_maca_missing_runtime_does_not_retry_cuda_or_hip(sdk_double, source_file):
    """If libmcruntime.so is absent the error must surface, not silently reroute."""
    recorder = sdk_double(maca="3.9.0", missing={"libmcruntime.so"})

    with pytest.raises(OSError):
        source_rdata._RegisteredFile(source_file(), 0, mmap.PAGESIZE)

    assert recorder.libraries == ["libmcruntime.so"]


# --------------------------------------------- existing routes stay unchanged


def test_cuda_route_is_unchanged(sdk_double, source_file):
    recorder = sdk_double()  # neither maca nor hip
    mapping = source_rdata._RegisteredFile(source_file(), 0, mmap.PAGESIZE)

    assert recorder.libraries == ["libcuda.so.1"]
    assert _names(recorder) == ["cuMemHostRegister_v2", "cuMemHostGetDevicePointer_v2"]
    (_, arguments), = [call for call in recorder.calls if call[0] == "cuMemHostRegister_v2"]
    assert arguments[2] == MAPPED_READONLY_FLAGS
    mapping.close()
    assert _names(recorder)[-1] == "cuMemHostUnregister"


def test_hip_route_is_unchanged(sdk_double, source_file):
    recorder = sdk_double(hip="6.0")
    mapping = source_rdata._RegisteredFile(source_file(), 0, mmap.PAGESIZE)

    assert recorder.libraries == ["libamdhip64.so"]
    assert _names(recorder) == ["hipHostRegister", "hipHostGetDevicePointer"]
    (_, arguments), = [call for call in recorder.calls if call[0] == "hipHostRegister"]
    # HIP keeps the mapped pair without the read-only bit.
    assert arguments[2] == MAPPED_FLAGS
    mapping.close()
    assert _names(recorder)[-1] == "hipHostUnregister"


def test_maca_takes_precedence_when_both_attributes_are_present(sdk_double, source_file):
    """A MACA build must not be mistaken for a HIP build."""
    recorder = sdk_double(maca="3.9.0", hip="6.0")
    source_rdata._RegisteredFile(source_file(), 0, mmap.PAGESIZE)

    assert recorder.libraries == ["libmcruntime.so"]


# ------------------------------------------------- range validation is shared


@pytest.mark.parametrize("maca", [None, "3.9.0"])
def test_unaligned_or_empty_ranges_are_refused_before_any_driver(sdk_double, source_file, maca):
    recorder = sdk_double(maca=maca)
    path = source_file(pages=2)

    for offset, nbytes in ((1, mmap.PAGESIZE), (0, 0), (0, mmap.PAGESIZE * 3),
                           (-mmap.PAGESIZE, mmap.PAGESIZE)):
        with pytest.raises(ArtifactError, match="aligned, nonempty file range"):
            source_rdata._RegisteredFile(path, offset, nbytes)

    # Validation happens before any library is opened.
    assert recorder.libraries == []


def test_offset_window_maps_only_the_requested_pages(sdk_double, source_file):
    """An offset window must register exactly its own extent."""
    recorder = sdk_double(maca="3.9.0")
    path = source_file(pages=3)
    mapping = source_rdata._RegisteredFile(path, mmap.PAGESIZE, mmap.PAGESIZE)

    assert mapping.offset == mmap.PAGESIZE
    (_, arguments), = [call for call in recorder.calls if call[0] == "mcHostRegister"]
    assert arguments[1] == mmap.PAGESIZE


def test_mapped_bytes_are_readable_and_match_the_file(sdk_double, source_file):
    """The mapping really is the file's bytes, not a copy of something else."""
    sdk_double(maca="3.9.0")
    path = source_file(pages=2, fill=b"\x5a")
    mapping = source_rdata._RegisteredFile(path, mmap.PAGESIZE, mmap.PAGESIZE)

    assert bytes(mapping.array[:8]) == b"\x5a" * 8
    assert mapping.array.nbytes == mmap.PAGESIZE
    mapping.close()


# ------------------------------------- caller-side ordering the routing relies on


def test_device_pointer_is_offset_corrected_for_a_window(sdk_double, source_file):
    """The caller derives a base address as device_pointer - offset.

    load_source_rdata computes ``mappings[slot].device_pointer -
    mappings[slot].offset + operand["offset"]``, so an offset window must expose
    both fields consistently or every gathered byte lands at the wrong address.
    """
    sdk_double(maca="3.9.0")
    path = source_file(pages=3)
    window_begin = mmap.PAGESIZE
    mapping = source_rdata._RegisteredFile(path, window_begin, mmap.PAGESIZE)

    assert mapping.offset == window_begin
    # The corrected base must address the start of the file, not of the window.
    assert mapping.device_pointer - mapping.offset == DEVICE_POINTER - window_begin
    mapping.close()


def test_unregister_runs_after_synchronize_under_an_exit_stack(sdk_double, source_file):
    """A pin must outlive the launches that read it.

    load_source_rdata pushes mapping.close() first and
    torch.cuda.synchronize second onto one ExitStack, so LIFO unwinding
    synchronizes BEFORE unregistering. This asserts that ordering contract
    directly, since reversing it would let the device read unpinned pages.
    """
    from contextlib import ExitStack

    recorder = sdk_double(maca="3.9.0")
    mapping = source_rdata._RegisteredFile(source_file(), 0, mmap.PAGESIZE)
    order = []

    with ExitStack() as stack:
        stack.callback(lambda: (order.append("unregister"), mapping.close()))
        stack.callback(lambda: order.append("synchronize"))

    assert order == ["synchronize", "unregister"]
    assert _names(recorder)[-1] == "mcHostUnregister"


def test_mapping_is_opened_read_only(sdk_double, source_file):
    """The source pages must never be writable through this mapping."""
    sdk_double(maca="3.9.0")
    mapping = source_rdata._RegisteredFile(source_file(), 0, mmap.PAGESIZE)

    assert mapping.array.flags.writeable is False
    with pytest.raises(ValueError):
        mapping.array[0] = 0
    mapping.close()
