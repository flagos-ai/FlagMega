# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hexagon FastRPC session launcher for unified CppCallGraphRuntime."""

from __future__ import annotations

from contextlib import ExitStack
from threading import RLock

from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.errors import RuntimeContractError
from flagmega.runtime.core.tensor_abi import _torch


class HexagonCppLauncher:
    """Bind verified C++ call graphs to FastRPC dmabuf memory and synchronous DSP launches."""

    def __init__(self, runtime) -> None:
        self._runtime = runtime
        self._session = None
        self._static_buffers: dict[tuple[int, int], object] = {}
        self._launch_lock = RLock()
        self._launch_report: dict[str, object] | None = None

    @property
    def resource_report(self):
        return self._launch_report

    def prepare(self, external_arguments) -> None:
        runtime = self._runtime
        runtime._validate_external_arguments(external_arguments)
        if self._session is None:
            library = resolve_artifact_path(runtime.artifact, runtime.codegen["library"])
            self._session = runtime.hal.open_session(library)

    def launch(self, external_arguments, *, stream=None) -> None:
        del stream
        runtime = self._runtime
        with self._launch_lock, ExitStack() as temporary:
            arguments = runtime._prepare_runtime_arguments(external_arguments)
            torch = _torch()
            session = self._session
            dynamic = {}
            writable = []
            bindings = []
            for index, value in enumerate(arguments):
                if type(value) is int:
                    bindings.append((None, value))
                    continue
                if not isinstance(value, torch.Tensor) or not value.is_contiguous():
                    raise RuntimeContractError("Hexagon launch requires contiguous host tensors or integer scalars.")

                is_external = index < len(external_arguments)
                storage = value.untyped_storage()
                offset = value.data_ptr() - storage.data_ptr()
                key = (storage.data_ptr(), storage.nbytes())
                buffers = dynamic if is_external else self._static_buffers
                if key not in buffers:
                    buffer = session.allocate(max(1, storage.nbytes()))
                    if is_external:
                        temporary.callback(session.free, buffer)
                    else:
                        try:
                            contents = torch.empty(0, dtype=torch.uint8).set_(storage)
                            buffer.tensor()[: storage.nbytes()].copy_(contents)
                        except BaseException:
                            session.free(buffer)
                            raise
                    buffers[key] = buffer
                buffer = buffers[key]
                bindings.append((buffer, offset))
                if is_external:
                    view = buffer.tensor().narrow(0, offset, value.nbytes).view(value.dtype).reshape(value.shape)
                    view.copy_(value)
                    writable.append((value, view))

            status, dsp_us, host_us = session.launch(bindings)
            if status:
                raise RuntimeContractError(f"Hexagon entry returned status {status}.")
            for value, view in writable:
                value.copy_(view)
            self._launch_report = {"dsp_us": dsp_us, "host_us": host_us}

    def release(self) -> None:
        with self._launch_lock:
            if self._session is not None:
                self._session.close()
                self._session = None
            self._static_buffers.clear()
