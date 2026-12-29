# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA explicit CUDA Graph builder backed by CUDA 12.3+ ``cuGraphAddNode``."""

from __future__ import annotations

import ctypes
from typing import Any
from weakref import finalize

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.graph_builder import (
    GraphCopyKind,
    GraphHostNodeSpec,
    GraphKernelNodeSpec,
    GraphMemcpyNodeSpec,
    validate_dependency_ids,
)
from flagmega.runtime.hal.nvidia.graph_abi import (
    CU_GRAPH_NODE_TYPE_HOST,
    CU_GRAPH_NODE_TYPE_KERNEL,
    CU_GRAPH_NODE_TYPE_MEMCPY,
    CU_MEMORYTYPE_DEVICE,
    CU_MEMORYTYPE_HOST,
    CUDAHostNodeParamsV2,
    CUDAKernelNodeParamsV3,
    CUDAMemcpy3DV2,
    CUDAMemcpyNodeParams,
    CUGraphNodeParams,
    CUHostFn,
    build_memcpy3d_params,
)


def _resolve_stream_void_p(stream: Any) -> ctypes.c_void_p:
    if stream is None:
        return ctypes.c_void_p(0)
    if isinstance(stream, ctypes.c_void_p):
        return stream
    cuda_stream = getattr(stream, "cuda_stream", None)
    if cuda_stream is not None:
        return ctypes.c_void_p(int(cuda_stream))
    return ctypes.c_void_p(int(stream))


def _device_index_from_spec(device: Any) -> int | None:
    if device is None:
        return None
    if type(device) is int:
        return device
    idx = getattr(device, "index", None)
    if type(idx) is int:
        return idx
    text = str(device)
    if ":" in text:
        tail = text.rsplit(":", 1)[-1]
        if tail.isdigit():
            return int(tail)
    return 0 if text == "cuda" else None


class CudaGraphDriver:
    """libcuda.so.1 binding separating core graph lifecycle from CUDA 12.3+ ``cuGraphAddNode``."""

    def __init__(self, library: Any | None = None) -> None:
        if library is None:
            try:
                library = ctypes.CDLL("libcuda.so.1")
            except OSError as error:
                raise RuntimeContractError(
                    "NVIDIA CUDA driver library (libcuda.so.1) is unavailable for graph execution."
                ) from error
        self._lib = library
        ptr = ctypes.c_void_p
        core_signatures = {
            "cuGraphInstantiateWithFlags": (ctypes.POINTER(ptr), ptr, ctypes.c_uint64),
            "cuGraphLaunch": (ptr, ptr),
            "cuGraphExecDestroy": (ptr,),
        }
        for name, argtypes in core_signatures.items():
            fn = getattr(library, name)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int
            setattr(self, name, fn)

        optional_signatures = {
            "cuCtxGetCurrent": (ctypes.POINTER(ptr),),
            "cuDevicePrimaryCtxRetain": (ctypes.POINTER(ptr), ctypes.c_int),
            "cuCtxSetCurrent": (ptr,),
            "cuStreamSynchronize": (ptr,),
            "cuCtxSynchronize": (),
            "cuGraphCreate": (ctypes.POINTER(ptr), ctypes.c_uint),
            "cuGraphDestroy": (ptr,),
            "cuGraphAddNode": (
                ctypes.POINTER(ptr),
                ptr,
                ctypes.POINTER(ptr),
                ctypes.c_size_t,
                ctypes.POINTER(CUGraphNodeParams),
            ),
            "cuGraphExecNodeSetParams": (ptr, ptr, ctypes.POINTER(CUGraphNodeParams)),
            "cuGraphExecMemcpyNodeSetParams": (ptr, ptr, ctypes.POINTER(CUDAMemcpy3DV2), ptr),
            "cuGetErrorString": (ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)),
        }
        for name, argtypes in optional_signatures.items():
            fn = getattr(library, name, None)
            if fn is not None:
                fn.argtypes = argtypes
                fn.restype = ctypes.c_int
            setattr(self, name, fn)

    @property
    def supports_explicit_graph(self) -> bool:
        return all(
            getattr(self, name, None) is not None
            for name in (
                "cuCtxGetCurrent",
                "cuGraphCreate",
                "cuGraphDestroy",
                "cuGraphAddNode",
                "cuGraphExecNodeSetParams",
            )
        )

    def check(self, status: int, action: str) -> None:
        if status == 0:
            return
        detail = f"CUDA error {status}"
        if self.cuGetErrorString is not None:
            msg = ctypes.c_char_p()
            if self.cuGetErrorString(int(status), ctypes.byref(msg)) == 0 and msg.value:
                detail = msg.value.decode(errors="replace")
        raise RuntimeContractError(f"{action} failed: {detail} (status={status}).")

    def context_for_device(self, device: Any = None) -> ctypes.c_void_p:
        dev_idx = _device_index_from_spec(device)
        if dev_idx is not None and self.cuDevicePrimaryCtxRetain is not None:
            ctx = ctypes.c_void_p()
            self.check(self.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev_idx), "cuDevicePrimaryCtxRetain")
            if self.cuCtxSetCurrent is not None:
                self.check(self.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
            return ctx
        if self.cuCtxGetCurrent is None:
            raise RuntimeContractError("cuCtxGetCurrent is unavailable on this CUDA driver.")
        ctx = ctypes.c_void_p()
        self.check(self.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        return ctx

    def synchronize_streams(self, streams: list[ctypes.c_void_p]) -> None:
        if not streams:
            return
        if self.cuStreamSynchronize is not None:
            for stream_ptr in streams:
                self.cuStreamSynchronize(stream_ptr)
        elif self.cuCtxSynchronize is not None:
            self.cuCtxSynchronize()


def _release_cuda_graph_handles(
    driver: CudaGraphDriver,
    exec_handle: ctypes.c_void_p | None,
    graph_handle: ctypes.c_void_p | None,
    launched_streams: list[ctypes.c_void_p],
    retained: list[Any],
) -> None:
    # Synchronize all streams that launched this graph BEFORE destroying handles
    # or releasing retained ctypes CFUNCTYPE callbacks / kernel parameter arrays,
    # because CUDA allows enqueued graphs to finish after cuGraphExecDestroy returns.
    if launched_streams and retained:
        driver.synchronize_streams(launched_streams)
    launched_streams.clear()
    if exec_handle is not None and exec_handle.value:
        driver.cuGraphExecDestroy(exec_handle)
    if graph_handle is not None and graph_handle.value:
        driver.cuGraphDestroy(graph_handle)
    retained.clear()


def _release_uninstantiated_graph(driver: CudaGraphDriver, handle_box: list[ctypes.c_void_p | None]) -> None:
    handle = handle_box[0]
    if handle is not None and handle.value and driver.cuGraphDestroy is not None:
        handle_box[0] = None
        driver.cuGraphDestroy(handle)


class CudaExecutableGraph:
    """Instantiated CUDA graph supporting zero-rebuild ``cuGraphExecNodeSetParams`` updates."""

    def __init__(
        self,
        driver: CudaGraphDriver,
        graph_handle: ctypes.c_void_p,
        exec_handle: ctypes.c_void_p,
        node_handles: dict[str, ctypes.c_void_p],
        memcpy_nodes: frozenset[str],
        retained: list[Any],
        context: ctypes.c_void_p,
    ) -> None:
        self._driver = driver
        self._graph_handle = graph_handle
        self._exec_handle = exec_handle
        self._node_handles = dict(node_handles)
        self._memcpy_nodes = memcpy_nodes
        self._retained = list(retained)
        self._launched_streams: list[ctypes.c_void_p] = []
        self._context = context
        self._closed = False
        self._finalizer = finalize(
            self,
            _release_cuda_graph_handles,
            driver,
            exec_handle,
            graph_handle,
            self._launched_streams,
            self._retained,
        )
        self._finalizer.atexit = False

    @property
    def node_ids(self) -> tuple[str, ...]:
        return tuple(self._node_handles)

    @property
    def handle(self) -> ctypes.c_void_p:
        return self._exec_handle

    def launch(self, stream: Any) -> None:
        if self._closed:
            raise RuntimeContractError("Cannot launch a closed CudaExecutableGraph.")
        stream_ptr = _resolve_stream_void_p(stream)
        self._driver.check(self._driver.cuGraphLaunch(self._exec_handle, stream_ptr), "cuGraphLaunch")
        if all(existing.value != stream_ptr.value for existing in self._launched_streams):
            self._launched_streams.append(stream_ptr)

    def update_memcpy_node(
        self,
        node_id: str,
        *,
        dst_ptr: int,
        src_ptr: int,
        nbytes: int,
        copy_kind: GraphCopyKind = "h2d",
    ) -> None:
        if self._closed:
            raise RuntimeContractError("Cannot update a closed CudaExecutableGraph.")
        if node_id not in self._memcpy_nodes:
            raise RuntimeContractError(f"Graph node {node_id!r} is not a registered memcpy node.")
        node_handle = self._node_handles[node_id]
        params = CUGraphNodeParams()
        params.type = CU_GRAPH_NODE_TYPE_MEMCPY
        params.params.memcpy.copyCtx = self._context
        params.params.memcpy.copyParams = build_memcpy3d_params(
            dst_ptr=dst_ptr, src_ptr=src_ptr, nbytes=nbytes, copy_kind=copy_kind,
        )
        self._driver.check(
            self._driver.cuGraphExecNodeSetParams(self._exec_handle, node_handle, ctypes.byref(params)),
            f"cuGraphExecNodeSetParams({node_id})",
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._finalizer()


class CudaExecutionGraphBuilder:
    """Build an explicit CUDA Graph via CUDA 12.3+ ``cuGraphAddNode``."""

    def __init__(
        self,
        driver: CudaGraphDriver | None = None,
        *,
        device: Any = None,
        context: ctypes.c_void_p | None = None,
    ) -> None:
        self._driver = CudaGraphDriver() if driver is None else driver
        if not self._driver.supports_explicit_graph:
            raise RuntimeContractError(
                "CUDA driver does not expose CUDA 12.3+ explicit graph APIs "
                "(cuGraphAddNode / cuGraphExecNodeSetParams)."
            )
        self._context = self._driver.context_for_device(device) if context is None else context
        handle = ctypes.c_void_p()
        self._driver.check(self._driver.cuGraphCreate(ctypes.byref(handle), 0), "cuGraphCreate")
        self._handle_box: list[ctypes.c_void_p | None] = [handle]
        self._finalizer = finalize(self, _release_uninstantiated_graph, self._driver, self._handle_box)
        self._finalizer.atexit = False
        self._node_handles: dict[str, ctypes.c_void_p] = {}
        self._memcpy_nodes: set[str] = set()
        self._retained: list[Any] = []
        self._instantiated = False

    def _require_open(self) -> ctypes.c_void_p:
        if self._instantiated or self._handle_box[0] is None:
            raise RuntimeContractError("CudaExecutionGraphBuilder is already closed or instantiated.")
        return self._handle_box[0]

    def close(self) -> None:
        if not self._instantiated:
            self._finalizer()
            self._retained.clear()

    def _add_node(self, node_id: str, depends_on: tuple[str, ...], params: CUGraphNodeParams) -> ctypes.c_void_p:
        graph_handle = self._require_open()
        deps = validate_dependency_ids(node_id, depends_on, self._node_handles)
        if deps:
            dep_array = (ctypes.c_void_p * len(deps))(*(self._node_handles[d] for d in deps))
            dep_ptr = ctypes.cast(dep_array, ctypes.POINTER(ctypes.c_void_p))
        else:
            dep_ptr = ctypes.POINTER(ctypes.c_void_p)()
        out_node = ctypes.c_void_p()
        self._driver.check(
            self._driver.cuGraphAddNode(
                ctypes.byref(out_node), graph_handle, dep_ptr, len(deps), ctypes.byref(params),
            ),
            f"cuGraphAddNode({node_id})",
        )
        self._node_handles[node_id] = out_node
        return out_node

    def add_kernel_node(self, spec: GraphKernelNodeSpec) -> None:
        params = CUGraphNodeParams()
        params.type = CU_GRAPH_NODE_TYPE_KERNEL
        k = params.params.kernel
        k.func = ctypes.c_void_p(spec.function_handle)
        k.gridDimX, k.gridDimY, k.gridDimZ = spec.grid
        k.blockDimX, k.blockDimY, k.blockDimZ = spec.block
        k.sharedMemBytes = spec.shared_mem_bytes
        if spec.kernel_params:
            storage: list[Any] = []
            ptrs = (ctypes.c_void_p * len(spec.kernel_params))()
            for idx, item in enumerate(spec.kernel_params):
                box = item if isinstance(item, ctypes._SimpleCData) else ctypes.c_uint64(int(item))
                storage.append(box)
                ptrs[idx] = ctypes.addressof(box)
            self._retained.append((storage, ptrs))
            k.kernelParams = ctypes.cast(ptrs, ctypes.POINTER(ctypes.c_void_p))
        self._add_node(spec.node_id, spec.depends_on, params)

    def add_memcpy_node(self, spec: GraphMemcpyNodeSpec) -> None:
        params = CUGraphNodeParams()
        params.type = CU_GRAPH_NODE_TYPE_MEMCPY
        params.params.memcpy.copyCtx = self._context
        params.params.memcpy.copyParams = build_memcpy3d_params(
            dst_ptr=spec.dst_ptr,
            src_ptr=spec.src_ptr,
            nbytes=spec.nbytes,
            copy_kind=spec.copy_kind,
        )
        self._add_node(spec.node_id, spec.depends_on, params)
        self._memcpy_nodes.add(spec.node_id)

    def add_host_node(self, spec: GraphHostNodeSpec) -> None:
        def _trampoline(_raw_user_data) -> None:
            spec.callback(spec.user_data)

        cb = CUHostFn(_trampoline)
        self._retained.append((cb, spec.callback, spec.user_data))
        params = CUGraphNodeParams()
        params.type = CU_GRAPH_NODE_TYPE_HOST
        params.params.host.fn = cb
        params.params.host.userData = ctypes.c_void_p(0)
        self._add_node(spec.node_id, spec.depends_on, params)

    def instantiate(self) -> CudaExecutableGraph:
        graph_handle = self._require_open()
        exec_handle = ctypes.c_void_p()
        self._driver.check(
            self._driver.cuGraphInstantiateWithFlags(ctypes.byref(exec_handle), graph_handle, 0),
            "cuGraphInstantiateWithFlags",
        )
        self._instantiated = True
        self._handle_box[0] = None
        self._finalizer.detach()
        return CudaExecutableGraph(
            driver=self._driver,
            graph_handle=graph_handle,
            exec_handle=exec_handle,
            node_handles=self._node_handles,
            memcpy_nodes=frozenset(self._memcpy_nodes),
            retained=self._retained,
            context=self._context,
        )


__all__ = [
    "CUHostFn",
    "CU_GRAPH_NODE_TYPE_HOST",
    "CU_GRAPH_NODE_TYPE_KERNEL",
    "CU_GRAPH_NODE_TYPE_MEMCPY",
    "CU_MEMORYTYPE_DEVICE",
    "CU_MEMORYTYPE_HOST",
    "CUDAHostNodeParamsV2",
    "CUDAKernelNodeParamsV3",
    "CUDAMemcpy3DV2",
    "CUDAMemcpyNodeParams",
    "CUGraphNodeParams",
    "CudaExecutableGraph",
    "CudaExecutionGraphBuilder",
    "CudaGraphDriver",
    "build_memcpy3d_params",
]
