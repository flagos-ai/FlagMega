# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind verified C++ call graphs to FastRPC memory and launches."""

from contextlib import ExitStack
from functools import cache
from threading import RLock

from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.entries.tensor_abi import _torch
from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime


class HexagonCallGraphRuntime(BaseCallGraphRuntime):
    """Use the ordinary call-graph ABI with synchronous Hexagon submission."""

    def __init__(self, artifact, manifest, module, kernel=None, **options):
        if kernel is not None:
            raise ArtifactError("Hexagon C++ artifacts require a native library.")
        super().__init__(artifact, manifest, module, **options)
        self._session = None
        self._static_buffers = {}
        self._launch_lock = RLock()
        self._launch_report = None

    def _load(self, device, **options):
        return super()._load(self.hal.runtime_device(_torch(), device, self.manifest["target"]), **options)

    @property
    def resource_report(self):
        return self._launch_report

    def _prepare_backend(self, external_arguments):
        self._validate_external_arguments(external_arguments)
        if self._session is None:
            library = resolve_artifact_path(self.artifact, self.codegen["library"])
            self._session = self.hal.open_session(library)
        self._prepared = ()
        self.prepare_count += 1
        self._mark_prepared()

    def _launch_prepared(self, external_arguments, *, stream=None):
        with self._launch_lock, ExitStack() as temporary:
            arguments = self._prepare_runtime_arguments(external_arguments)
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

    def _release_backend(self):
        with self._launch_lock:
            if self._session is not None:
                self._session.close()
                self._session = None
            self._static_buffers.clear()


@cache
def _typed_runtime(interface):
    if interface is None:
        return HexagonCallGraphRuntime
    return type(f"Hexagon{interface.__name__.removesuffix('Entry')}Runtime", (interface, HexagonCallGraphRuntime), {})


def create_hexagon_runtime(artifact, manifest, module, kernel=None, **options):
    from flagmega.runtime.entries.entry_selection import entry_interface

    return _typed_runtime(entry_interface(module))(artifact, manifest, module, kernel, **options)
