# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Submit CUDA work to an explicit stream from a current device context."""

import ctypes
from functools import lru_cache
from weakref import finalize

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.nvidia.graph_builder import CudaGraphDriver


class CudaAsyncSubmit:
    def __init__(self, *, library=None):
        self._library = ctypes.CDLL("libcuda.so.1") if library is None else library
        self._graph_driver = CudaGraphDriver(library=self._library)
        pointer = ctypes.c_void_p
        signatures = {
            "cuMemcpyHtoDAsync_v2": (ctypes.c_uint64, pointer, ctypes.c_size_t, pointer),
            "cuStreamWaitEvent": (pointer, pointer, ctypes.c_uint),
            "cuEventRecord": (pointer, pointer),
        }
        for name, argtypes in signatures.items():
            function = getattr(self._library, name)
            function.argtypes = argtypes
            function.restype = ctypes.c_int
            setattr(self, name, function)
        for name in ("cuGraphInstantiateWithFlags", "cuGraphLaunch", "cuGraphExecDestroy"):
            setattr(self, name, getattr(self._graph_driver, name))
        self.cuGraphUpload = getattr(self._library, "cuGraphUpload", None)
        if self.cuGraphUpload is not None:
            self.cuGraphUpload.argtypes = (pointer, pointer)
            self.cuGraphUpload.restype = ctypes.c_int

    @staticmethod
    def check(result):
        if result:
            raise RuntimeContractError(f"CUDA asynchronous submission failed with status {result}.")

    def instantiate(self, graph, *, stream=None):
        return CudaGraphExec(graph, self, stream=stream)


class CudaGraphExec:
    def __init__(self, graph, driver, *, stream=None):
        # Keep the PyTorch capture and its memory pool alive for the exec.
        self._graph = graph
        self._driver = driver
        handle = ctypes.c_void_p()
        driver.check(driver.cuGraphInstantiateWithFlags(ctypes.byref(handle), graph.raw_cuda_graph(), 0))
        self._handle = handle
        cleanup = finalize(self, driver.cuGraphExecDestroy, handle)
        cleanup.atexit = False
        self._stream = stream
        if stream is not None and driver.cuGraphUpload is not None:
            try:
                driver.check(driver.cuGraphUpload(handle, stream))
            except BaseException:
                cleanup()
                raise

    @property
    def handle(self):
        return self._handle

    def launch(self, stream):
        self._driver.check(self._driver.cuGraphLaunch(self._handle, stream))

    def replay(self):
        self.launch(self._stream)


@lru_cache(maxsize=1)
def cuda_async_submit():
    return CudaAsyncSubmit()
