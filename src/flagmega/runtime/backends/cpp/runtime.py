# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native C++ call-graph execution and resource ownership."""

from __future__ import annotations

import ctypes as ctypes
from collections.abc import Mapping
from pathlib import Path

from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.backends.cpp.cpp_launch import _cpp_program_stream as _cpp_program_stream
from flagmega.runtime.backends.cpp.cpp_launch import _cuda_device_guard as _cuda_device_guard
from flagmega.runtime.backends.cpp.cpp_launch import _device_pointer as _device_pointer
from flagmega.runtime.backends.cpp.library import _CppPackageLibrary
from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime


def _cpu_host_isa() -> frozenset[str] | None:
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return None
    features: set[str] = set()
    for line in cpuinfo.splitlines():
        name, separator, value = line.partition(":")
        if separator and name.strip().lower() == "features":
            features.update(value.split())
    return frozenset(features)

def _validate_cpu_execution_contract(codegen) -> None:
    contract = codegen.get("cpu_execution") if isinstance(codegen, Mapping) else None
    if not isinstance(contract, Mapping):
        raise RuntimeContractError(
            "CPU Artifact has no execution/ISA contract; rebuild it with the current backend."
        )
    from flagmega.abi.native.host_worker_policy import (
        HOST_WORKER_EXECUTION_POLICY,
        validate_host_execution_policy,
        validate_weight_quantization_contract,
    )
    wire_policy = contract.get("execution_policy")
    if wire_policy not in ("cpu-worker/v1", "emulated-grid/v1"):
        raise RuntimeContractError(f"Unsupported CPU execution policy {wire_policy!r}.")
    policy = HOST_WORKER_EXECUTION_POLICY if wire_policy == "cpu-worker/v1" else wire_policy
    try:
        _, worker_count = validate_host_execution_policy(policy, contract.get("worker_count"))
    except (TypeError, ValueError) as error:
        raise RuntimeContractError(str(error)) from error
    try:
        quantization = validate_weight_quantization_contract(contract.get("weight_quantization"), policy)
    except ValueError as error:
        raise RuntimeContractError(str(error)) from error
    if quantization != contract.get("weight_quantization"):
        raise RuntimeContractError(
            "CPU Artifact weight quantization is inconsistent with its execution policy."
        )
    if contract.get("worker_count") not in (None, worker_count):
        raise RuntimeContractError(
            "CPU Artifact worker_count is inconsistent with its execution policy."
        )
    if policy == HOST_WORKER_EXECUTION_POLICY and contract.get("worker_count") != worker_count:
        raise RuntimeContractError("CPU worker Artifact requires an explicit worker_count.")
    if contract.get("target_architecture") != "aarch64":
        raise RuntimeContractError("CPU Artifact target architecture must be aarch64.")
    required_isa = contract.get("required_isa")
    if not isinstance(required_isa, (list, tuple)) or any(
        not isinstance(feature, str) for feature in required_isa
    ):
        raise RuntimeContractError("CPU Artifact has an invalid ISA requirement list.")
    if required_isa:
        host_isa = _cpu_host_isa()
        missing = set(required_isa) if host_isa is None else set(required_isa) - host_isa
        if missing:
            raise RuntimeContractError(
                "CPU Artifact requires unsupported or undetectable host ISA features: "
                + ", ".join(sorted(missing))
            )


class CppCallGraphRuntime(BaseCallGraphRuntime):
    """Bind, admit and launch a generated native shared library."""

    from flagmega.runtime.backends.cpp.cpp_profiling import (
        acknowledge_clock as acknowledge_clock,
    )
    from flagmega.runtime.backends.cpp.cpp_profiling import (
        acknowledge_cpp_program_trace as acknowledge_cpp_program_trace,
    )
    from flagmega.runtime.backends.cpp.cpp_profiling import (
        acknowledge_profile as acknowledge_profile,
    )
    from flagmega.runtime.backends.cpp.cpp_profiling import (
        attach_profile_sink as attach_profile_sink,
    )
    from flagmega.runtime.backends.cpp.cpp_profiling import (
        calibrate_profile_clock as calibrate_profile_clock,
    )
    from flagmega.runtime.backends.cpp.cpp_profiling import (
        collect_cpp_program_trace as collect_cpp_program_trace,
    )
    from flagmega.runtime.backends.cpp.cpp_profiling import (
        complete_cpp_programs as complete_cpp_programs,
    )
    from flagmega.runtime.backends.cpp.cpp_profiling import (
        enqueue_cpp_program_trace as enqueue_cpp_program_trace,
    )
    from flagmega.runtime.backends.cpp.cpp_profiling import (
        launch_profiled as launch_profiled,
    )
    from flagmega.runtime.backends.cpp.cpp_profiling import (
        profile_event_observation as profile_event_observation,
    )
    from flagmega.runtime.backends.cpp.cpp_profiling import (
        profile_failure as profile_failure,
    )
    from flagmega.runtime.backends.cpp.cpp_profiling import (
        profile_identity as profile_identity,
    )

    def __init__(self, artifact, manifest, ir_module, kernel=None, *, hal=None, package_descriptor=None,
                 trust_verified=False):
        if kernel is not None:
            raise ArtifactError("A C++ package has no JIT kernel object; the loader must pass None.")
        super().__init__(
            artifact, manifest, ir_module, hal=hal, package_descriptor=package_descriptor,
            trust_verified=trust_verified,
        )

    def load(self, device: str = "cuda:0", *, shared_rdata=None, worker_count=None):
        if str(self.manifest.get("target") or "") == "cpu-aarch64":
            _validate_cpu_execution_contract(self.codegen)
        if worker_count is not None:
            self._requested_worker_count = worker_count
        result = super().load(device, shared_rdata=shared_rdata)
        if worker_count is not None:
            self._cpp_library()
        return result

    def _has_readonly_device_layout(self) -> bool:
        return self.codegen.get("readonly_device_layout") is not None

    def _transform_readonly_pool(self, pool):
        contract = self.codegen.get("readonly_device_layout")
        if contract is not None:
            from flagmega.abi.memory.readonly_layout import apply_cpp_readonly_layout
            return apply_cpp_readonly_layout(pool, contract, self.ir_module)
        return pool

    def _cpp_library(self) -> _CppPackageLibrary:
        library = getattr(self, "_library_handle", None)
        if library is None:
            name = self.codegen.get("library")
            if not isinstance(name, str) or not name:
                raise ArtifactError(
                    "C++ artifact codegen descriptor names no built library."
                )
            if self.codegen.get('cpp_programs') is not None:
                from flagmega.runtime.programs.cpp_programs import CppProgramLibrary, verified_cpp_programs
                if "sections" in self.manifest:
                    programs = verified_cpp_programs(self.codegen, self.ir_module, package=self.package_descriptor)
                    sections = {v['name']: v for v in self.manifest['sections']}
                    library_sha256 = sections['codegen.library']['sha256']
                    source_path = resolve_artifact_path(Path(self.artifact), self.codegen['source'])
                else:
                    programs = self.codegen['cpp_programs']
                    files = self.manifest.get('files') or {}
                    file_entry = files.get(name) if isinstance(files, Mapping) else None
                    library_sha256 = (
                        file_entry.get('sha256')
                        if isinstance(file_entry, Mapping)
                        else self.codegen.get('library_sha256')
                    )
                    source_path = None
                library = CppProgramLibrary(resolve_artifact_path(Path(self.artifact), name), programs,
                    library_sha256=library_sha256,
                    source_path=source_path,
                    source_sha256=self.codegen.get('source_sha256'), profile=self.codegen.get('program_profile'),
                    counter_epoch_plan=self.codegen.get('cpp_counter_epoch_plan'))
                self._library_handle = library
                return library
            library = _CppPackageLibrary(
                resolve_artifact_path(Path(self.artifact), name),
                expected_arguments=len(self.runtime_binding["signature"]),
                abi_version=int(self.codegen.get("launch_abi_version", 1)),
                resource_admission=self.codegen.get("launch_admission") == "cuda-occupancy-cooperative/v1",
                operator_profile=self.codegen.get("operator_profile"),
                runtime_dim_count=len(self._runtime_dim_names),
                execution_contract=self.codegen.get("cpu_execution"),
                worker_count=getattr(self, "_requested_worker_count", None),
            )
            self._library_handle = library
        return library

    def _prepare_backend(self, external_arguments: tuple[object, ...]) -> None:
        """Validate arguments and bind the library; nothing is JIT-compiled.

        NVIDIA queries the compiled function and occupancy before preparation
        and again before launch. COREX retains its software SM-count bound.
        """

        if self.codegen.get('cpp_programs') is not None:
            return self._prepare_cpp_programs(external_arguments)
        self._require_loaded()
        self._validate_external_arguments(external_arguments)
        import torch
        with _cuda_device_guard(torch, self._device):
            self._cpp_resource_report = self._cpp_library().validate_resources()
            contract = self.codegen.get("launch_scratch")
            if contract is not None and getattr(self, "_cpp_scratch", None) is None:
                if (not isinstance(contract, Mapping) or contract.get("kind") != "grid-barrier-counters/v1"
                        or contract.get("dtype") != "int32" or contract.get("reset") != "per-launch-stream"
                        or type(contract.get("count")) is not int or contract["count"] <= 0
                        or type(contract.get("nbytes")) is not int or contract["nbytes"] % 4 != 0
                        or contract["nbytes"] < 4 * contract["count"]
                        or contract["count"] != self.codegen.get("grid_barrier_counter_slots")):
                    raise ArtifactError("C++ launch scratch does not match its barrier counter contract.")
                self._cpp_scratch = torch.empty((contract["nbytes"] // 4,), dtype=torch.int32, device=self._device)
                self._cpp_scratch_stream = None
            if self._cpp_resource_report is not None:
                self._cpp_resource_report.update(
                    grid=list(self.codegen["grid"]), block_threads=self.codegen["block_threads"],
                    cooperative_grid=bool(self.codegen.get("distributed_entry")),
                    launch_scratch_bytes=0 if contract is None else contract["nbytes"],
                )
        profile = self.codegen.get("operator_profile")
        if profile is not None:
            from flagmega.runtime.profiling.operator_profile import ProfileSession
            self._operator_profile_session = ProfileSession(
                profile, grid=self.codegen["grid"], block_threads=self.codegen["block_threads"])
            self._operator_profile_trace = torch.empty((profile["trace_nbytes"] // 8,),
                dtype=torch.uint64, device=self._device)
            with torch.cuda.device(self._device):
                self._operator_profile_device_identity=self._cpp_library().profile_device_identity()
                self._operator_profile_events=[]
                try:
                    for _ in range(3):
                        self._operator_profile_events.append(self._cpp_library().profile_event_create())
                except BaseException:
                    for event in self._operator_profile_events:
                        self._cpp_library().profile_event_destroy(event)
                    self._operator_profile_events=[]
                    raise
                self._operator_clock_output=torch.empty((4,),dtype=torch.uint64,device=self._device)
                self._operator_clock_state={'known_complete':True,'pending':False,'raw':None,'error':None}
        self._prepared = ()
        self.prepare_count += 1
        self._mark_prepared()

    def _can_capture_backend(self) -> bool:
        # Managed program frames have their own graph lifetime protocol.
        return (getattr(self, "_fixed_graph_stream", None) is not None and not self._runtime_dim_names
                and self.codegen.get("cpp_programs") is None and self.codegen.get("operator_profile") is None)

    def _launch_external(self, external_arguments, *, stream=None, capture_graph=True):
        if (capture_graph and self._can_capture_backend()
                and self._replay_step_graph(external_arguments, stream)):
            return
        self._launch_prepared(external_arguments, stream=stream)

    @property
    def resource_report(self):
        return getattr(self, "_cpp_resource_report", None)

    def _launch_prepared(
        self, external_arguments: tuple[object, ...], *, stream=None, dynamic_descriptors=()
    ) -> None:
        self._require_prepared()
        if self.codegen.get('cpp_programs') is not None:
            return self._launch_cpp_programs(external_arguments, stream=stream)
        if self.codegen.get("operator_profile") is not None:
            sink = getattr(self, "_operator_profile_sink", None)
            if not callable(sink) or getattr(self, "_operator_profile_sink_failed", False):
                raise RuntimeContractError(
                    "Diagnostic artifact requires an explicit healthy eager token sink; graph profiling unsupported."
                )
            epoch, raw = self.launch_profiled(external_arguments, stream=stream)
            try:
                ack=sink(epoch, raw)  # Binary+index persistence before buffer reuse.
                self._operator_profile_session.consume(epoch,ack)
            except BaseException as error:
                self._operator_profile_sink_failed = True
                self._operator_profile_session.fail(error,raw=raw,stage='durable_sink',failure_sink=getattr(self,'_operator_profile_failure_sink',None))
                raise
            return
        dims = self._validate_external_arguments(external_arguments)
        pool_arguments = tuple(
            self._pool_values[str(pool["name"])]
            for pool in self.runtime_binding["pools"]
        )
        if stream is None:
            import torch

            if torch.device(self._device).type == "cuda":
                stream = torch.cuda.current_stream(self._device).cuda_stream
            else:
                # The CPU target's launch ignores the stream handle entirely.
                stream = 0
        else:
            stream = getattr(stream, "cuda_stream", stream)
        scratch = getattr(self, "_cpp_scratch", None)
        if scratch is not None:
            previous = self._cpp_scratch_stream
            if previous is not None and previous != int(stream):
                raise RuntimeContractError("A C++ runtime with launch scratch is bound to its first CUDA stream; "
                                           "prepare another runtime instance for a different or concurrent stream.")
            self._cpp_scratch_stream = int(stream)
        import torch
        with _cuda_device_guard(torch, self._device):
            options = {}
            if dims:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeContractError("Native runtime dimensions require an eager launch.")
                options["runtime_dims"] = tuple(dims[symbol] for symbol in self._runtime_dim_names)
            self._cpp_library().launch(
                tuple(_device_pointer(value) for value in (*external_arguments, *pool_arguments)),
                int(stream), scratch=0 if scratch is None else _device_pointer(scratch), **options,
            )

    def _cpp_program_roots(self, external_arguments):
        dims = self._validate_external_arguments(external_arguments)
        return (*external_arguments, *(self._pool_values[p["name"]] for p in self.runtime_binding["pools"]),
                *(dims[symbol] for symbol in self._runtime_dim_names))

    def _prepare_cpp_programs(self, external_arguments):
        import torch

        from flagmega.runtime.programs.cpp_programs import CppCounterEpochFrame, CppProgramFrame
        self._require_loaded()
        roots = self._cpp_program_roots(external_arguments)
        old = getattr(self, '_cpp_program_frame', None)
        if old is not None:
            old.require_releasable()
        with torch.cuda.device(self._device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeContractError('Native program preparation is forbidden during capture.')
            if isinstance(old, CppCounterEpochFrame):
                old.release()
            library = self._cpp_library()
            device = torch.cuda.current_device()
            self._cpp_resource_report = library.prepare(device=device)
            size = max((e['scratch_nbytes'] for e in library.manifest['entries']), default=0)
            self._cpp_scratch = torch.zeros((size,), dtype=torch.uint8, device=self._device) if size else None
            if library.counter_epoch_plan is not None:
                self._cpp_program_frame = CppCounterEpochFrame(library, roots, device=device,
                    scratch=self._cpp_scratch.data_ptr(), scratch_bytes=size,
                    keepalive=(self, self._cpp_scratch, *self._pool_values.values()))
            else:
                self._cpp_program_frame = CppProgramFrame(library, roots, device=device,
                    scratch=self._cpp_scratch.data_ptr() if size else 0, scratch_bytes=size)
            if library.profile is not None:
                trace_bytes = library.profile['trace_nbytes']
                self._cpp_program_trace = torch.empty((trace_bytes // 8,), dtype=torch.uint64, device=self._device)
                self._cpp_program_frame.configure_trace(self._cpp_program_trace.data_ptr(), trace_bytes)
        self._prepared = ()
        self.prepare_count += 1
        self._mark_prepared()

    def _launch_cpp_programs(self, external_arguments, *, stream=None):
        import torch
        roots = self._cpp_program_roots(external_arguments)
        with _cpp_program_stream(torch, self._device, stream) as selected:
            frame = self._cpp_program_frame
            capturing = torch.cuda.is_current_stream_capturing()
            if capturing and self._runtime_dim_names:
                raise RuntimeContractError("Native runtime dimensions require an eager launch.")
            if frame.library.counter_epoch_plan is not None:
                frame.submit(roots, selected, capturing=capturing)
            else:
                if capturing and getattr(self, "_capturing_managed_step_graph", False):
                    frame = type(frame)(frame.library, roots, device=frame.device,
                        scratch=frame.scratch, scratch_bytes=frame.scratch_bytes)
                    self._cpp_captured_frame = frame
                frame.bind(roots)
                frame.enqueue(int(selected.cuda_stream), capturing=capturing)

    def capture_cpp_programs(self, external_arguments, *, stream=None, before=None, after=None, keepalive=()):
        """Capture the complete normal plan and return its managed replay owner.

        Raw torch.cuda.graph around a counter-epoch launch is rejected. Update
        captured tensor contents in place and use this returned wrapper only.
        before/after retain original same-graph input updates and GPU feedback;
        keepalive must contain their additional tensor roots.
        """
        self._require_prepared()
        import torch
        frame = self._cpp_program_frame
        if self._runtime_dim_names:
            raise RuntimeContractError("Native runtime dimensions require an eager launch.")
        if frame.library.counter_epoch_plan is None:
            raise RuntimeContractError('Managed counter epoch capture requires an explicit normal plan.')
        self._validate_external_arguments(external_arguments)
        with _cpp_program_stream(torch, self._device, stream) as selected:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeContractError('Nested counter epoch graph capture is unsupported.')
            roots = (*external_arguments, *(self._pool_values[str(p['name'])] for p in self.runtime_binding['pools']))
            return frame.capture(roots, selected, torch, before=before, after=after, keepalive=keepalive)

    def retire_cpp_program_graphs(self):
        """Actually retire owned graphs, including a failed capture quarantine."""
        import torch
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeContractError('Graph retirement requires execution outside capture.')
        frame = self._cpp_program_frame
        if frame.library.counter_epoch_plan is None:
            raise RuntimeContractError('No managed counter epoch graph owner.')
        frame.retire_graphs()


    def close(self, *, synchronize=True):
        frame = getattr(self, '_cpp_program_frame', None)
        if frame is not None and frame.pending and synchronize:
            import torch
            if torch.cuda.is_current_stream_capturing() or frame.captured:
                raise RuntimeContractError('Complete and release the owned graph before closing its native frame.')
            if frame.library.counter_epoch_plan is not None:
                frame.synchronize()
            else:
                frame.complete(lambda: torch.cuda.synchronize(torch.device(self._device)))
            synchronize = False
        return super().close(synchronize=synchronize)

    def _release_backend(self) -> None:
        frame = getattr(self, '_cpp_program_frame', None)
        if frame is not None:
            frame.require_releasable()
            if frame.library.counter_epoch_plan is not None:
                frame.release()
        session=getattr(self,'_operator_profile_session',None)
        clock=getattr(self,'_operator_clock_state',None)
        if session is not None and not session.safe_release:
            raise RuntimeContractError(
                "Pending/failed diagnostic resources quarantined; archive/owned stream completion required before "
                "release."
            )
        if clock and clock["pending"]:
            raise RuntimeContractError(
                "Clock resources quarantined after failure; owned child completion/archive required."
            )
        for event in getattr(self, "_operator_profile_events", []):
            self._cpp_library().profile_event_destroy(event)
        self._operator_profile_events=[]
        self._cpp_program_frame = None
        self._cpp_program_trace = None
        self._cpp_trace_observation = None
        self._operator_profile_sink = None
        self._operator_profile_sink_failed = False
        self._operator_profile_trace = None
        self._operator_profile_session = None
        self._cpp_scratch = None
        self._cpp_resource_report = None
        self._cpp_scratch_stream = None
        self._library_handle = None


def create_cpp_tir_runtime(artifact, manifest, ir_module, kernel=None, *, hal=None, package_descriptor=None,
                           trust_verified=False):
    from flagmega.runtime.entries.entry_selection import entry_interface

    interface = entry_interface(ir_module)
    adapter = CppCallGraphRuntime if interface is None else _CPP_ADAPTERS.get(interface)
    if adapter is None:
        name = interface.__name__.removesuffix("Entry")
        adapter = type(f"GeneratedCppTir{name}Module", (interface, CppCallGraphRuntime), {})
        _CPP_ADAPTERS[interface] = adapter
    options = {"hal": hal, "package_descriptor": package_descriptor}
    if trust_verified:
        options["trust_verified"] = True
    return adapter(artifact, manifest, ir_module, kernel, **options)

_CPP_ADAPTERS: dict[type, type] = {}
