# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Runtime device properties and the hardware abstraction contract."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import Any, Protocol

from flagmega.abi.memory.resources import ResourceContract
from flagmega.errors import ArtifactError, RuntimeContractError


@dataclass(frozen=True)
class DeviceProperties:
    platform: str
    device_index: int
    sm_count: int
    warp_size: int
    compute_capability: tuple[int, int] | None
    max_shared_memory_bytes: int
    max_threads_per_sm: int
    max_blocks_per_sm: int
    # Warp-group granularity required for joint DAG residency. NVIDIA requires
    # complete four-warp groups; platforms without warp groups admit any count.
    joint_warpgroup_warps: int = 4


@dataclass(frozen=True)
class DiagnosticTargetSpec:
    codegen_backend: str
    native_target: Mapping[str, Any]


class DeviceHal(Protocol):
    platform: str
    device_type: str
    stream_attr: str
    graph_class_name: str
    event_clock_label: str
    is_unified_memory: bool
    supports_async_offload: bool
    supports_split_serve_vmm: bool
    prefers_stable_token_buffers: bool
    # Element dtypes a backend can expose as derived source roots, mapped to
    # their byte width. Empty means the backend derives no source roots.
    source_root_dtypes: Mapping[str, int]

    def supports_target(self, target: str) -> bool: ...
    def supports_vmm(self, device_index: int = 0) -> bool: ...
    def mem_info(self, device: Any) -> tuple[int, int]: ...
    def prepare_device_io(self, torch: Any) -> None: ...
    def device_namespace(self, torch: Any) -> Any: ...
    def device_context(self, torch: Any, device: Any) -> Any: ...
    def stream_pointer(self, stream: Any) -> Any: ...
    def stream_handle(self, stream: Any) -> int: ...
    def create_stream(self, device: Any) -> Any: ...
    def current_stream(self, device: Any) -> Any: ...
    def wrap_stream(self, torch: Any, device: Any, stream: Any) -> Any: ...
    def create_event(self, *, enable_timing: bool = False) -> Any: ...
    def synchronize_device(self, device: Any) -> None: ...
    def graph_cls(self, torch: Any) -> Any: ...
    def graph_ctx(self, torch: Any) -> Any: ...
    def graph_pool_handle(self, torch: Any) -> Any: ...
    def is_capturing(self, torch: Any, device: Any) -> bool: ...
    def event_clock_source(self, device_name: str) -> str: ...
    def event_clock_resolution_ns(
        self, namespace: Any, device: Any, device_name: str, *, record: Any, elapsed_ns: Any,
    ) -> int: ...
    def diagnostic_resource_target_spec(self, target: str) -> DiagnosticTargetSpec | None: ...
    def memcpy_h2d_async(self, dst_device_ptr: int, src_host_ptr: int, nbytes: int, stream: Any) -> None: ...
    def memcpy_d2h_async(self, dst_host_ptr: int, src_device_ptr: int, nbytes: int, stream: Any) -> None: ...
    def memcpy_d2d_async(self, dst_device_ptr: int, src_device_ptr: int, nbytes: int, stream: Any) -> None: ...
    def alloc_pinned_mapped(self, nbytes: int) -> tuple[int, int]: ...
    def free_pinned_mapped(self, host_ptr: int) -> None: ...
    def register_host_readonly(self, host_ptr: int, nbytes: int) -> int: ...
    def unregister_host(self, host_ptr: int) -> None: ...
    def vmm_backend(self, device_index: int = 0) -> Any: ...
    def prepare_process_environment(self, target: str) -> None: ...
    def query_device_properties(self, device: Any, target: str) -> DeviceProperties: ...
    def validate_device(self, torch: Any, device: Any, target: str) -> None: ...
    def runtime_device(self, torch: Any, device: Any, target: str) -> Any: ...
    def map_readonly_file(self, torch: Any, path: Any, *, offset: int, nbytes: int, device: Any) -> Any | None: ...
    def create_cpp_launcher(self, runtime: Any) -> Any | None: ...
    def validate_artifact_storage(self, manifest: Mapping[str, object], target: str) -> None: ...
    def validate_execution_contract(self, codegen: Mapping[str, object]) -> None: ...
    def supports_cold_expert_staging(self, target: str) -> bool: ...
    def supports_direct_binary_param_types(self, params: Sequence[tuple[int, str]]) -> bool: ...
    def direct_binary_integer_fits(self, ty: str, value: object) -> bool: ...
    def load_direct_binary_kernel(
        self, *, binary_bytes: bytes, binary_sha256: str, metadata: Mapping[str, Any],
        params: Sequence[tuple[int, str]], pointer_alignments: Mapping[int, int],
        device_index: int, driver: Any = None,
    ) -> Any | None: ...
    def encode_tensor_map_descriptor(
        self, *, base_ptr: int, swizzle: int, item_size: int, host_dtype: int,
        block_shape: Sequence[int], shape: Sequence[int], strides: Sequence[int],
        padding: int, driver_utils: Any = None,
    ) -> bytes: ...
    def build_resource_contract(
        self, codegen: Mapping[str, object], target: str, *,
        capability_snapshot: Mapping[str, object] | None = None,
        requires_grid_wide_sync: bool = False, device: Any = None,
        diagnostic_resources: Any = None,
    ) -> ResourceContract: ...
    def compilation_options(
        self, contract: ResourceContract, target: str, *,
        floating_point_contract: str | None = None, num_stages: int | None = None,
        launch_pdl: bool | None = None,
    ) -> dict[str, object]: ...
    def supports_triton_step_graph(self, device: Any) -> bool: ...
    def supports_device_graph(self, device: Any) -> bool: ...
    def minimum_workspace_bytes(self, codegen: Mapping[str, object]) -> int: ...
    def triton_program_context(self, module: Any) -> Any: ...
    def triton_program_grid(self, grid: tuple, partition: Mapping, device: Any) -> tuple: ...
    def triton_program_options(self, module: Any, target: str, device: Any, spec: Mapping, grid: tuple,
                               contract: ResourceContract, context: Any) -> tuple[ResourceContract, dict]: ...
    def verify_triton_program_resources(self, spec: Mapping, instance: Any, context: Any) -> None: ...
    def materialize_source_roots(
        self, torch: Any, pool_values: Mapping[str, object], views: Any,
    ) -> tuple[object, ...]: ...
    def compilation_knobs(self, target: str) -> Any: ...
    def verify_joint_dag_device(self, device: Any, target: str) -> DeviceProperties: ...
    def configure_joint_shared_carveout(
        self, prepared: Any, required_bytes: int, physical_capacity: int,
    ) -> int | None: ...


class BaseDeviceHal:
    platform = ""
    device_type = "cuda"
    stream_attr = "cuda_stream"
    graph_class_name = "CUDAGraph"
    event_clock_label = "CUDA"
    shared_memory_limits: Mapping[str, int] = {}
    warp_size = 32
    is_unified_memory = False
    supports_async_offload = False
    supports_split_serve_vmm = False
    prefers_stable_token_buffers = False
    source_root_dtypes: Mapping[str, int] = {}

    def source_root_dtype_itemsize(self, dtype: str) -> int | None:
        return self.source_root_dtypes.get(dtype)

    def supports_target(self, target: str) -> bool:
        return target in self.shared_memory_limits

    def prepare_process_environment(self, target: str) -> None:
        pass

    def shared_memory_capacity(self, target, snapshot=None):
        value = (snapshot or {}).get("max_shared_memory_bytes")
        if type(value) is int and value > 0:
            return value
        return self.shared_memory_limits.get(target, ResourceContract.shared_memory_capacity_bytes)

    def validate_device(self, torch, device, target):
        namespace = self.device_namespace(torch)
        expected = self.device_type
        available = namespace is not None and bool(getattr(namespace, "is_available", lambda: False)())
        if not str(device).startswith(expected) or not available:
            raise RuntimeContractError(
                f"Executable target {target!r} requires a {expected}-compatible device, got {device!r}.")
        if not self.supports_target(target):
            raise RuntimeContractError(f"Unsupported executable FlagMega target {target!r}.")

    def validate_worker_count(self, manifest: Mapping[str, object], *, device: object, worker_count: object) -> None:
        raise ArtifactError("Runtime worker_count requires a loaded cpu-worker/v1 Artifact.")

    def runtime_device(self, torch, device, target):
        return device

    def map_readonly_file(self, torch, path, *, offset: int, nbytes: int, device):
        return None

    def create_cpp_launcher(self, runtime):
        return None

    def validate_artifact_storage(self, manifest, target):
        """Validate artifact dtype storage requirements against the platform."""
        return None

    def validate_execution_contract(self, codegen: Mapping[str, object]) -> None:
        """Validate platform-specific runtime execution/ISA contracts."""
        return None

    def supports_cold_expert_staging(self, target: str) -> bool:
        return False

    def supports_direct_binary_param_types(self, params: Sequence[tuple[int, str]]) -> bool:
        return False

    def direct_binary_integer_fits(self, ty: str, value: object) -> bool:
        return False

    def load_direct_binary_kernel(
        self, *, binary_bytes: bytes, binary_sha256: str, metadata: Mapping[str, Any],
        params: Sequence[tuple[int, str]], pointer_alignments: Mapping[int, int],
        device_index: int, driver: Any = None,
    ) -> Any | None:
        return None

    def encode_tensor_map_descriptor(
        self, *, base_ptr: int, swizzle: int, item_size: int, host_dtype: int,
        block_shape: Sequence[int], shape: Sequence[int], strides: Sequence[int],
        padding: int, driver_utils: Any = None,
    ) -> bytes:
        raise RuntimeContractError(
            f"Hardware tensor-map descriptors are not supported for platform {self.platform!r}."
        )

    def query_device_properties(self, device, target):
        import torch

        namespace = self.device_namespace(torch)
        if namespace is None:
            raise RuntimeContractError(
                f"Device properties are unavailable for platform {self.platform!r} ({target!r})."
            )
        props = namespace.get_device_properties(device)
        index = getattr(torch.device(device), "index", None)
        cc = (props.major, props.minor) if hasattr(props, "major") else None
        return DeviceProperties(
            self.platform, namespace.current_device() if index is None else index,
            props.multi_processor_count, self.warp_size, cc,
            getattr(props, "shared_memory_per_multiprocessor", 0),
            getattr(props, "max_threads_per_multiprocessor", 2048 if cc == (9, 0) else 1536),
            getattr(props, "max_blocks_per_multiprocessor", 24 if cc == (8, 9) else 32),
        )

    def diagnostic_resource_target_spec(self, target: str) -> DiagnosticTargetSpec | None:
        return None

    def build_resource_contract(self, codegen, target, *, capability_snapshot=None,
                                requires_grid_wide_sync=False, device=None, diagnostic_resources=None):
        if diagnostic_resources is not None and self.diagnostic_resource_target_spec(target) is None:
            raise ArtifactError("Diagnostic resources require the NVIDIA SM90 Triton runtime.")
        return ResourceContract(
            compute_num_warps=int(codegen["num_warps"]), resident_blocks_per_sm=1,
            requires_grid_wide_sync=requires_grid_wide_sync,
            shared_memory_capacity_bytes=self.shared_memory_capacity(target, capability_snapshot),
            diagnostic_resources=diagnostic_resources,
        )

    def compilation_options(self, contract, target, *, floating_point_contract=None,
                            num_stages=None, launch_pdl=None):
        if launch_pdl is not None:
            raise ValueError("launch_pdl requires a strict bool and NVIDIA target.")
        options = {"num_warps": contract.compute_num_warps}
        if floating_point_contract == "strict":
            options["enable_fp_fusion"] = False
        if num_stages is not None:
            if type(num_stages) is not int or not 1 <= num_stages <= 8:
                raise ValueError(f"num_stages must be in [1, 8], got {num_stages}")
            options["num_stages"] = num_stages
        return options

    def supports_triton_step_graph(self, device):
        return False

    def supports_device_graph(self, device):
        """Return whether this device HAL supports managed device-graph capture (Triton & C++)."""
        fn = getattr(self, "supports_triton_step_graph", None)
        return False if fn is None else bool(fn(device))

    def minimum_workspace_bytes(self, codegen: Mapping[str, object]) -> int:
        """Return the device-specific minimum for private trace workspace."""
        return 0

    def triton_program_context(self, module):
        return None

    def triton_program_grid(self, grid, partition, device):
        return grid

    def triton_program_options(self, module, target, device, spec, grid, contract, context):
        if {"launch_pdl", "enable_static_shared"} & spec.keys():
            raise ArtifactError("Program requests NVIDIA-only compilation options.")
        options = self.compilation_options(
            contract, target, floating_point_contract=module.metadata.get("floating_point_contract"),
        )
        declared = spec.get("compile_options")
        if declared is not None:
            if (
                not isinstance(declared, Mapping) or not declared
                or not declared.keys() <= {"num_stages", "enable_fp_fusion"}
                or type(declared.get("num_stages", 1)) is not int or declared.get("num_stages", 1) < 1
                or type(declared.get("enable_fp_fusion", True)) is not bool
            ):
                raise ArtifactError("Invalid checked program compile options.")
            options.update(declared)
        if "maxnreg" in spec:
            contract = replace(contract, registers_per_thread_limit=min(
                contract.registers_per_thread_limit, spec["maxnreg"]))
            options["maxnreg"] = spec["maxnreg"]
        return contract, options

    def verify_triton_program_resources(self, spec, instance, context):
        pass

    def materialize_source_roots(self, torch, pool_values, views):
        raise RuntimeContractError(
            f"Target platform {self.platform or 'unknown'} does not support source pointer roots."
        )

    @contextmanager
    def compilation_knobs(self, target: str) -> Iterator[None]:
        yield

    def verify_joint_dag_device(self, device, target):
        raise RuntimeContractError(f"Concurrent kernel programs require a supported NVIDIA target, got {target!r}.")

    def configure_joint_shared_carveout(self, prepared, required_bytes, physical_capacity):
        """Request a device cache preference covering the joint DAG frontier.

        Returns the configured shared-memory carveout percentage, or None when
        the platform exposes no equivalent driver setting.
        """
        return None

    def supports_vmm(self, device_index: int = 0) -> bool:
        return False

    def prepare_device_io(self, torch: Any) -> None:
        return None

    def device_namespace(self, torch: Any) -> Any:
        if self.is_unified_memory or self.device_type == "cpu":
            return None
        self.prepare_device_io(torch)
        return getattr(torch, self.device_type, None)

    def device_context(self, torch: Any, device: Any) -> Any:
        namespace = self.device_namespace(torch)
        return nullcontext() if namespace is None else namespace.device(device)

    def stream_pointer(self, stream: Any) -> Any:
        if hasattr(stream, self.stream_attr):
            return getattr(stream, self.stream_attr)
        return stream

    def stream_handle(self, stream: Any) -> int:
        return int(self.stream_pointer(stream))

    def wrap_stream(self, torch: Any, device: Any, stream: Any) -> Any:
        namespace = self.device_namespace(torch)
        if namespace is None:
            return None
        args = () if device is None else (device,)
        if stream is None:
            return namespace.current_stream(*args)
        if hasattr(stream, "record_event"):
            return stream
        pointer = self.stream_handle(stream)
        current = namespace.current_stream(*args)
        if self.stream_handle(current) == pointer:
            return current
        external = getattr(namespace, "ExternalStream", None)
        if external is not None:
            return external(pointer) if device is None else external(pointer, device=device)
        default = namespace.default_stream(*args)
        if self.stream_handle(default) == pointer:
            return default
        raise RuntimeContractError(
            "This PyTorch backend cannot wrap an external stream handle. "
            "Pass the PyTorch stream object or select it as the current stream."
        )

    def graph_cls(self, torch: Any) -> Any:
        namespace = self.device_namespace(torch)
        return None if namespace is None else getattr(namespace, self.graph_class_name, None)

    def graph_ctx(self, torch: Any) -> Any:
        namespace = self.device_namespace(torch)
        return None if namespace is None else getattr(namespace, "graph", None)

    def graph_pool_handle(self, torch: Any) -> Any:
        namespace = self.device_namespace(torch)
        handle_fn = None if namespace is None else getattr(namespace, "graph_pool_handle", None)
        return None if handle_fn is None else handle_fn()

    def instantiate_graph(self, graph: Any) -> Any:
        """Wrap a captured device graph in an executable handle with ``launch(stream_handle)``."""

        class _ReplayGraph:
            def launch(self, _stream_handle: int) -> None:
                graph.replay()

        return _ReplayGraph()

    def is_capturing(self, torch: Any, device: Any) -> bool:
        namespace = self.device_namespace(torch)
        check = None if namespace is None else getattr(namespace, "is_current_stream_capturing", None)
        if check is None:
            return False
        with namespace.device(device):
            return bool(check())

    def event_clock_source(self, device_name: str) -> str:
        return f"{self.event_clock_label} events on {device_name}"

    def event_clock_resolution_ns(
        self,
        namespace: Any,
        device: Any,
        device_name: str,
        *,
        record: Any,
        elapsed_ns: Any,
    ) -> int:
        return 500

    def mem_info(self, device: Any) -> tuple[int, int]:
        if self.is_unified_memory or self.device_type == "cpu":
            return (0, 0)
        import torch

        namespace = self.device_namespace(torch)
        if namespace is not None and getattr(namespace, "is_available", lambda: False)():
            mem_get_info = getattr(namespace, "mem_get_info", None)
            if mem_get_info is not None:
                try:
                    return tuple(int(v) for v in mem_get_info(device))
                except RuntimeError:
                    return (0, 0)
        return (0, 0)

    def create_stream(self, device: Any) -> Any:
        if self.is_unified_memory or self.device_type == "cpu":
            return None
        import torch
        namespace = self.device_namespace(torch)
        if namespace is None:
            raise RuntimeContractError(f"Device {device!r} does not provide streams.")
        return namespace.Stream(device=device)

    def current_stream(self, device: Any) -> Any:
        if self.is_unified_memory or self.device_type == "cpu":
            return None
        import torch
        namespace = self.device_namespace(torch)
        return None if namespace is None else namespace.current_stream(device)

    def create_event(self, *, enable_timing: bool = False) -> Any:
        if self.is_unified_memory or self.device_type == "cpu":
            return None
        import torch
        namespace = self.device_namespace(torch)
        return None if namespace is None else namespace.Event(enable_timing=enable_timing)

    def synchronize_device(self, device: Any) -> None:
        if self.is_unified_memory or self.device_type == "cpu":
            return
        import torch
        namespace = self.device_namespace(torch)
        if namespace is not None and getattr(namespace, "is_available", lambda: True)():
            namespace.synchronize(device)

    def _unified_memcpy_or_raise(self, dst: int, src: int, nbytes: int, label: str) -> None:
        if self.is_unified_memory:
            if nbytes > 0 and dst != src:
                import ctypes
                ctypes.memmove(dst, src, nbytes)
            return
        raise RuntimeContractError(f"Async {label} memcpy is not implemented for platform {self.platform!r}.")

    def memcpy_h2d_async(self, dst_device_ptr: int, src_host_ptr: int, nbytes: int, stream: Any) -> None:
        self._unified_memcpy_or_raise(dst_device_ptr, src_host_ptr, nbytes, "H2D")

    def memcpy_d2h_async(self, dst_host_ptr: int, src_device_ptr: int, nbytes: int, stream: Any) -> None:
        self._unified_memcpy_or_raise(dst_host_ptr, src_device_ptr, nbytes, "D2H")

    def memcpy_d2d_async(self, dst_device_ptr: int, src_device_ptr: int, nbytes: int, stream: Any) -> None:
        self._unified_memcpy_or_raise(dst_device_ptr, src_device_ptr, nbytes, "D2D")

    def alloc_pinned_mapped(self, nbytes: int) -> tuple[int, int]:
        raise RuntimeContractError(f"Pinned mapped host allocation is not implemented for platform {self.platform!r}.")

    def free_pinned_mapped(self, host_ptr: int) -> None:
        if self.is_unified_memory:
            return
        raise RuntimeContractError(f"Pinned mapped host free is not implemented for platform {self.platform!r}.")

    def register_host_readonly(self, host_ptr: int, nbytes: int) -> int:
        if self.is_unified_memory:
            return host_ptr
        raise RuntimeContractError(f"Host page registration is not implemented for platform {self.platform!r}.")

    def unregister_host(self, host_ptr: int) -> None:
        if self.is_unified_memory:
            return
        raise RuntimeContractError(f"Host page unregistration is not implemented for platform {self.platform!r}.")

    def vmm_backend(self, device_index: int = 0) -> Any:
        raise RuntimeContractError(f"Virtual memory management (VMM) is not supported for platform {self.platform!r}.")

    def create_graph_builder(self, device: Any = None) -> Any | None:
        del device
        return None
