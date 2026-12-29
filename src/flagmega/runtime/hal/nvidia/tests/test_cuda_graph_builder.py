# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for NVIDIA explicit cuGraphAddNode builder, callback safety, and driver fallback."""

from __future__ import annotations

import ctypes
import gc

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.graph_builder import (
    GraphHostNodeSpec,
    GraphKernelNodeSpec,
    GraphMemcpyNodeSpec,
)
from flagmega.runtime.hal.nvidia.async_submit import CudaAsyncSubmit
from flagmega.runtime.hal.nvidia.graph_builder import (
    CU_GRAPH_NODE_TYPE_HOST,
    CU_GRAPH_NODE_TYPE_KERNEL,
    CU_GRAPH_NODE_TYPE_MEMCPY,
    CU_MEMORYTYPE_DEVICE,
    CU_MEMORYTYPE_HOST,
    CudaExecutionGraphBuilder,
    CudaGraphDriver,
    CUDAKernelNodeParamsV3,
    CUDAMemcpyNodeParams,
    CUGraphNodeParams,
    CUHostFn,
)
from flagmega.runtime.hal.nvidia.hal import NvidiaDeviceHal


class _FakeSymbol:
    def __init__(self, fn) -> None:
        self._fn = fn
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self._fn(*args)


class _FakeCudaDriverLib:
    """In-memory mock of libcuda.so.1 validating cuGraphAddNode, sync-before-free, and updates."""

    def __init__(self, *, include_explicit_graph: bool = True) -> None:
        self.next_handle = 100
        self.retained_device_indices: list[int] = []
        self.created_graphs: list[int] = []
        self.destroyed_graphs: list[int] = []
        self.destroyed_execs: list[int] = []
        self.synced_streams: list[int] = []
        self.added_nodes: list[dict[str, object]] = []
        self.updated_nodes: list[dict[str, object]] = []
        self.launched: list[tuple[int, int]] = []
        self.pending_host_fn_addrs: list[int] = []
        self.fail_on: str | None = None

        core = (
            "cuGraphInstantiateWithFlags", "cuGraphLaunch", "cuGraphExecDestroy",
            "cuStreamSynchronize", "cuCtxSynchronize",
            "cuMemcpyHtoDAsync_v2", "cuStreamWaitEvent", "cuEventRecord",
        )
        explicit = (
            "cuCtxGetCurrent", "cuDevicePrimaryCtxRetain", "cuCtxSetCurrent",
            "cuGraphCreate", "cuGraphDestroy", "cuGraphAddNode", "cuGraphExecNodeSetParams",
        )
        for name in core + (explicit if include_explicit_graph else ()):
            setattr(self, name, _FakeSymbol(getattr(self, f"_impl_{name}")))

    def _alloc(self) -> int:
        val = self.next_handle
        self.next_handle += 1
        return val

    def _impl_cuCtxGetCurrent(self, out_ctx):
        out_ctx._obj.value = 0xCAFE
        return 0

    def _impl_cuDevicePrimaryCtxRetain(self, out_ctx, dev_idx):
        self.retained_device_indices.append(int(dev_idx))
        out_ctx._obj.value = 0xD000 + int(dev_idx)
        return 0

    def _impl_cuCtxSetCurrent(self, ctx):
        del ctx
        return 0

    def _impl_cuGraphCreate(self, out_graph, flags):
        assert flags == 0
        h = self._alloc()
        out_graph._obj.value = h
        self.created_graphs.append(h)
        return 0

    def _impl_cuGraphDestroy(self, graph):
        self.destroyed_graphs.append(int(graph.value))
        return 0

    def _impl_cuGraphAddNode(self, out_node, graph, deps, num_deps, params_ptr):
        if self.fail_on == "cuGraphAddNode":
            return 1
        p = params_ptr._obj
        dep_handles = tuple(int(deps[i]) for i in range(int(num_deps)))
        node_h = self._alloc()
        out_node._obj.value = node_h
        record: dict[str, object] = {
            "handle": node_h,
            "graph": int(graph.value),
            "type": int(p.type),
            "deps": dep_handles,
        }
        if p.type == CU_GRAPH_NODE_TYPE_KERNEL:
            k = p.params.kernel
            record["func"] = int(k.func)
            record["grid"] = (int(k.gridDimX), int(k.gridDimY), int(k.gridDimZ))
            record["block"] = (int(k.blockDimX), int(k.blockDimY), int(k.blockDimZ))
            record["shared"] = int(k.sharedMemBytes)
        elif p.type == CU_GRAPH_NODE_TYPE_MEMCPY:
            cp = p.params.memcpy.copyParams
            record["src_type"] = int(cp.srcMemoryType)
            record["dst_type"] = int(cp.dstMemoryType)
            record["src_ptr"] = int(cp.srcHost) if cp.srcMemoryType == CU_MEMORYTYPE_HOST else int(cp.srcDevice)
            record["dst_ptr"] = int(cp.dstHost) if cp.dstMemoryType == CU_MEMORYTYPE_HOST else int(cp.dstDevice)
            record["nbytes"] = int(cp.WidthInBytes)
        elif p.type == CU_GRAPH_NODE_TYPE_HOST:
            # Store ONLY the raw function pointer address (like native CUDA does)
            # so any premature GC of the Python CFUNCTYPE object would crash!
            fn_addr = ctypes.cast(p.params.host.fn, ctypes.c_void_p).value
            record["fn_addr"] = fn_addr
            self.pending_host_fn_addrs.append(fn_addr)
        self.added_nodes.append(record)
        return 0

    def _impl_cuGraphInstantiateWithFlags(self, out_exec, graph, flags):
        assert flags == 0
        h = self._alloc()
        out_exec._obj.value = h
        return 0

    def _impl_cuGraphLaunch(self, exec_h, stream):
        self.launched.append((int(exec_h.value), int(stream.value or 0)))
        return 0

    def _impl_cuStreamSynchronize(self, stream):
        self.synced_streams.append(int(stream.value or 0))
        # Simulate in-flight GPU work executing the host callback right before sync returns.
        for addr in list(self.pending_host_fn_addrs):
            CUHostFn(addr)(None)
        self.pending_host_fn_addrs.clear()
        return 0

    def _impl_cuCtxSynchronize(self):
        for addr in list(self.pending_host_fn_addrs):
            CUHostFn(addr)(None)
        self.pending_host_fn_addrs.clear()
        return 0

    def _impl_cuGraphExecDestroy(self, exec_h):
        self.destroyed_execs.append(int(exec_h.value))
        return 0

    def _impl_cuGraphExecNodeSetParams(self, exec_h, node_h, params_ptr):
        p = params_ptr._obj
        cp = p.params.memcpy.copyParams
        self.updated_nodes.append({
            "exec": int(exec_h.value),
            "node": int(node_h.value),
            "type": int(p.type),
            "src_ptr": int(cp.srcHost) if cp.srcMemoryType == CU_MEMORYTYPE_HOST else int(cp.srcDevice),
            "dst_ptr": int(cp.dstHost) if cp.dstMemoryType == CU_MEMORYTYPE_HOST else int(cp.dstDevice),
            "nbytes": int(cp.WidthInBytes),
        })
        return 0

    def _impl_cuMemcpyHtoDAsync_v2(self, dst, src, nbytes, stream):
        return 0

    def _impl_cuStreamWaitEvent(self, stream, event, flags):
        return 0

    def _impl_cuEventRecord(self, event, stream):
        return 0


class _PyTorchLikeStream:
    def __init__(self, handle: int) -> None:
        self.cuda_stream = handle


def test_cuda_graph_node_params_abi_offsets():
    # Verified against CUDA 12.8 / 13.0 / 13.1 cuda.h on x86_64 Linux.
    assert ctypes.sizeof(CUGraphNodeParams) == 256
    assert CUGraphNodeParams.type.offset == 0
    assert CUGraphNodeParams.params.offset == 16
    assert CUGraphNodeParams.reserved2.offset == 248
    assert CUDAKernelNodeParamsV3.kernelParams.offset == 40
    assert CUDAMemcpyNodeParams.copyCtx.offset == 8
    assert CUDAMemcpyNodeParams.copyParams.offset == 16


def test_cuda_execution_graph_builder_kernel_memcpy_host_and_inplace_update():
    lib = _FakeCudaDriverLib()
    driver = CudaGraphDriver(library=lib)
    builder = CudaExecutionGraphBuilder(driver=driver, device="cuda:1")
    assert lib.retained_device_indices == [1]

    host_called: list[str] = []
    builder.add_kernel_node(
        GraphKernelNodeSpec(
            node_id="router",
            function_handle=0x1111,
            grid=(4, 1, 1),
            block=(128, 1, 1),
            shared_mem_bytes=1024,
            kernel_params=(0xAA00, 16),
        )
    )
    builder.add_host_node(
        GraphHostNodeSpec(
            node_id="trace_cb",
            callback=lambda payload: host_called.append(str(payload)),
            user_data="layer0",
            depends_on=("router",),
        )
    )
    builder.add_memcpy_node(
        GraphMemcpyNodeSpec(
            node_id="gather_w",
            dst_ptr=0xD000,
            src_ptr=0x8000,
            nbytes=4096,
            copy_kind="h2d",
            depends_on=("router",),
        )
    )
    builder.add_kernel_node(
        GraphKernelNodeSpec(
            node_id="routed_expert",
            function_handle=0x3333,
            grid=(8, 1, 1),
            block=(128, 1, 1),
            depends_on=("gather_w", "trace_cb"),
        )
    )

    graph = builder.instantiate()
    assert graph.node_ids == ("router", "trace_cb", "gather_w", "routed_expert")
    router_h = lib.added_nodes[0]["handle"]
    host_h = lib.added_nodes[1]["handle"]
    memcpy_h = lib.added_nodes[2]["handle"]
    assert lib.added_nodes[1]["deps"] == (router_h,)
    assert lib.added_nodes[2]["deps"] == (router_h,)
    assert lib.added_nodes[3]["deps"] == (memcpy_h, host_h)
    assert lib.added_nodes[2]["src_type"] == CU_MEMORYTYPE_HOST
    assert lib.added_nodes[2]["dst_type"] == CU_MEMORYTYPE_DEVICE

    # Zero-rebuild in-place update via cuGraphExecNodeSetParams.
    graph.update_memcpy_node("gather_w", dst_ptr=0xD000, src_ptr=0x9000, nbytes=4096, copy_kind="h2d")
    assert len(lib.updated_nodes) == 1
    assert lib.updated_nodes[0]["node"] == memcpy_h
    assert lib.updated_nodes[0]["src_ptr"] == 0x9000

    # Rejects updating a non-memcpy node or zero-byte memcpy.
    with pytest.raises(RuntimeContractError, match="not a registered memcpy node"):
        graph.update_memcpy_node("router", dst_ptr=0xD000, src_ptr=0x9000, nbytes=64)
    with pytest.raises(RuntimeContractError, match="positive nbytes"):
        graph.update_memcpy_node("gather_w", dst_ptr=0xD000, src_ptr=0x9000, nbytes=0)

    # Launch accepts PyTorch-like stream object; close() synchronizes stream BEFORE freeing callback!
    graph.launch(_PyTorchLikeStream(0x5555))
    assert lib.launched == [(int(graph.handle.value), 0x5555)]
    graph.close()
    assert lib.synced_streams == [0x5555]
    assert host_called == ["layer0"]
    assert int(graph.handle.value) in lib.destroyed_execs
    assert lib.created_graphs[0] in lib.destroyed_graphs


def test_cuda_graph_callback_survives_launch_then_gc():
    lib = _FakeCudaDriverLib()
    driver = CudaGraphDriver(library=lib)
    builder = CudaExecutionGraphBuilder(driver=driver)
    observed: list[str] = []
    builder.add_host_node(
        GraphHostNodeSpec(node_id="cb", callback=lambda payload: observed.append(str(payload)), user_data="gc-safe")
    )
    graph = builder.instantiate()
    graph.launch(0x7777)
    del graph
    gc.collect()
    assert lib.synced_streams == [0x7777]
    assert observed == ["gc-safe"]
    assert len(lib.destroyed_execs) == 1
    assert len(lib.destroyed_graphs) == 1


def test_capture_only_driver_without_cugraph_add_node_works_for_async_submit_and_hal_fallback():
    lib = _FakeCudaDriverLib(include_explicit_graph=False)
    submit = CudaAsyncSubmit(library=lib)
    assert submit.cuGraphInstantiateWithFlags is submit._graph_driver.cuGraphInstantiateWithFlags
    assert submit._graph_driver.supports_explicit_graph is False
    # HAL cleanly returns None instead of crashing when explicit-graph APIs are absent.
    assert NvidiaDeviceHal().create_graph_builder("cuda:0", driver=submit._graph_driver) is None


def test_abandoned_builder_destroys_native_graph_on_close_and_error():
    lib = _FakeCudaDriverLib()
    driver = CudaGraphDriver(library=lib)
    builder = CudaExecutionGraphBuilder(driver=driver)
    lib.fail_on = "cuGraphAddNode"
    with pytest.raises(RuntimeContractError, match="cuGraphAddNode"):
        builder.add_memcpy_node(
            GraphMemcpyNodeSpec(node_id="m", dst_ptr=0x200, src_ptr=0x100, nbytes=64, copy_kind="h2d")
        )
    builder.close()
    assert lib.created_graphs == lib.destroyed_graphs
