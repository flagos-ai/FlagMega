# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared call-graph storage, validation, and execution lifecycle."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from threading import RLock

from flagmega.abi.package.runtime_binding import (
    DEVICE_CONTEXT_ABI,
    DEVICE_CONTEXT_ARGUMENTS,
    DEVICE_CONTEXT_HANDLES,
    runtime_dimension_arguments,
)
from flagmega.errors import ArtifactError, IRVerificationError, RuntimeContractError
from flagmega.ir import verify_buffer_plan
from flagmega.ir.types.dim_expr import Dimension
from flagmega.runtime.core.lifecycle import RuntimeModule
from flagmega.runtime.core.tensor_descriptor import TensorDescriptorCache
from flagmega.runtime.hal import builtin_device_hal
from flagmega.runtime.hal.base import DeviceHal
from flagmega.runtime.memory.readonly.residency import MADV_HUGEPAGE as MADV_HUGEPAGE
from flagmega.runtime.memory.readonly.residency import MADV_WILLNEED as MADV_WILLNEED
from flagmega.runtime.memory.readonly.residency import MAP_ANONYMOUS as MAP_ANONYMOUS
from flagmega.runtime.memory.readonly.residency import MAP_FIXED as MAP_FIXED
from flagmega.runtime.memory.readonly.residency import MAP_PRIVATE as MAP_PRIVATE
from flagmega.runtime.memory.readonly.residency import PROT_READ as PROT_READ
from flagmega.runtime.memory.readonly.residency import PROT_WRITE as PROT_WRITE
from flagmega.runtime.memory.readonly.residency import _apply_rdata_memory_policy as _apply_rdata_memory_policy
from flagmega.runtime.memory.readonly.residency import _rdata_memory_actions as _rdata_memory_actions
from flagmega.runtime.memory.readonly.residency import _rdata_memory_policy_from_env as _rdata_memory_policy_from_env
from flagmega.runtime.programs.execution.call_graph_capture import _CapturedCallGraph as _CapturedCallGraph
from flagmega.runtime.programs.execution.call_graph_capture_impl import CallGraphCapture
from flagmega.runtime.programs.execution.call_graph_dispatch import CallGraphDispatch
from flagmega.runtime.programs.execution.call_graph_pools import CallGraphPools
from flagmega.runtime.programs.execution.call_graph_resources import CallGraphResources
from flagmega.runtime.programs.extension import build_call_graph_extension
from flagmega.runtime.programs.function_offsets import (
    validate_function_offset_tables,
)


def _validate_source_root_specs(manifest, binding, codegen, pools, supported_dtypes):
    views = tuple(codegen.get("source_root_views", ()))
    binding_views = tuple(binding.get("source_root_views", ()))
    if bool(views) != bool(binding_views):
        raise ArtifactError("Source root views differ from the runtime binding.")
    if not views:
        return ()
    if binding_views != views:
        raise ArtifactError("Source root views differ from the runtime binding.")
    pool_records = {str(pool["storage"]): pool for pool in pools}
    names = set()
    for view in views:
        if not isinstance(view, Mapping):
            raise ArtifactError("Source root view entries must be mappings.")
        name, storage, dtype = (str(view.get(key, "")) for key in ("name", "storage", "dtype"))
        itemsize = int(view.get("itemsize", 0))
        nbytes = int(view.get("nbytes", -1))
        pool = pool_records.get(storage)
        expected_itemsize = supported_dtypes.get(dtype)
        if (
            not name.isidentifier()
            or name in names
            or pool is None
            or str(view.get("pool_name")) != str(pool["name"])
            or expected_itemsize is None
            or itemsize != expected_itemsize
            or nbytes != int(pool["nbytes"])
            or nbytes % itemsize
        ):
            raise ArtifactError(f"Invalid source root view {storage}/{dtype}.")
        names.add(name)
    return views


class BaseCallGraphRuntime(CallGraphPools, CallGraphCapture, CallGraphDispatch, CallGraphResources, RuntimeModule):
    """Own the validated call ABI, runtime allocations, and invocation lifecycle."""

    _counter_slots = 0
    _counter_argument_names = ()
    _counter_values = None
    _function_offset_affine = ()
    _trust_verified = False

    def __init__(self, artifact: Path, manifest: dict[str, object], ir_module, *,
                 hal: DeviceHal | None = None, package_descriptor=None, trust_verified: bool = False) -> None:
        super().__init__()
        self.artifact = artifact
        self.manifest = manifest
        self.ir_module = ir_module
        self.codegen = manifest["codegen"]
        self.hal = hal or builtin_device_hal(str(manifest.get("target") or ""))
        self.package_descriptor = package_descriptor
        self._trust_verified = bool(trust_verified)
        self._diagnostic_resources = None
        binding = self.codegen.get("runtime_binding")
        if not isinstance(binding, Mapping):
            raise ArtifactError("TIR call-graph artifact has no runtime binding.")
        self.runtime_binding = binding
        self._runtime_dim_names = runtime_dimension_arguments(binding)
        self._external_shapes = tuple(
            (edge, tuple(Dimension.from_data(axis) for axis in edge["logical_shape"]))
            for edge in binding.get("external_dim_bindings", ())
        )
        self.buffer_plan = (
            ir_module.serve_buffer_plan
            if getattr(ir_module, "is_serve_artifact", False)
            else verify_buffer_plan(ir_module)
        )
        self._execution_extension = build_call_graph_extension(self)
        persistent_request = ir_module.metadata.get("persistent_window_resources")
        persistent_plan = self.codegen.get("persistent_window_resources")
        if persistent_request is not None or persistent_plan is not None:
            from flagmega.abi.package.package_plan import plain_package_value
            from flagmega.ir.schemas.persistent_window import plan_window_resources

            try:
                expected_persistent = plan_window_resources(
                    persistent_request, binding["pools"], self.codegen.get("kernels"),
                    self.codegen.get("device_window_storage"),
                )
            except IRVerificationError as error:
                raise ArtifactError(str(error)) from error
            if plain_package_value(expected_persistent) != plain_package_value(persistent_plan):
                raise ArtifactError("Persistent window resources differ from the typed module request.")
        # None is the unprepared state. A native library can use an empty
        # tuple once its entries have been admitted.
        self._prepared: tuple | None = None
        self._program_dag = None
        self._step_graphs = OrderedDict()
        self._seen_step_graph_keys = OrderedDict()
        self._step_graph_stream = None
        self._step_graph_last_stream = None
        self._step_graph_lock = RLock()
        self._step_graph_compatible = False
        self._pool_values: dict[str, object] = {}
        self._device_window = None
        self._device_dptr = None
        self._tensor_descriptors = TensorDescriptorCache()
        self._function_offset_values = ()
        self._function_offset_affine = ()
        self._function_offset_last_dims: list[int | None] = []
        self.prepare_count = 0
        self.graph_replay_count = 0
        self._fixed_graph_stream = self._graph_pool = None

        arguments = tuple(binding.get("arguments", ()))
        pools = tuple(binding.get("pools", ()))
        signature = tuple(str(value) for value in binding.get("signature", ()))
        ordered = (*arguments, *pools)
        expected = tuple(str(value["name"]) for value in ordered)
        if signature != expected:
            raise ArtifactError(
                "TIR runtime binding signature does not match arguments and pools."
            )
        self._source_root_views = _validate_source_root_specs(
            self.manifest, binding, self.codegen, pools,
            getattr(self.hal, "source_root_dtypes", {}),
        )
        typed_pool_names = {str(view["pool_name"]) for view in self._source_root_views}
        source_roots = tuple(name for name in expected if name not in typed_pool_names)
        raw_specs = self.codegen.get("host_tensor_descriptor_specs", ())
        if not isinstance(raw_specs, (tuple, list)):
            raise ArtifactError(
                "TIR host tensor descriptor specs must be a sequence."
            )
        self._descriptor_specs = tuple(raw_specs)
        try:
            descriptor_names = TensorDescriptorCache.validate_specs(
                self._descriptor_specs, source_names=expected
            )
        except RuntimeContractError as error:
            raise ArtifactError(
                f"Invalid TIR host tensor descriptor ABI: {error}"
            ) from error
        self._needs_device_dptr = bool(
            self.codegen.get("distributed_device_dptr", False)
        )
        context_abi = self.codegen.get("device_context_abi")
        if context_abi not in (None, "runtime-handles/v1", DEVICE_CONTEXT_ABI):
            raise ArtifactError(f"Unsupported distributed device context ABI: {context_abi!r}.")
        if context_abi is not None and not self._needs_device_dptr:
            raise ArtifactError("A distributed device context ABI requires a device context.")
        self._context_argument_names = (
            DEVICE_CONTEXT_ARGUMENTS if context_abi == DEVICE_CONTEXT_ABI else
            DEVICE_CONTEXT_HANDLES if context_abi == "runtime-handles/v1" else ("device_dptr",)
        ) if self._needs_device_dptr else ()
        if set(descriptor_names).intersection(("device_dptr", *self._context_argument_names)):
            raise ArtifactError("Host tensor descriptor name conflicts with a device context argument.")
        # Template-requested int64 counters: one runtime-owned allocation,
        # zeroed at every prepare and never reused for other data.
        self._counter_slots = int(self.codegen.get("counter_slots", 0) or 0)
        counter_argument = self.codegen.get("counter_slot_argument")
        if self._counter_slots < 0 or bool(self._counter_slots) != bool(counter_argument):
            raise ArtifactError("Invalid template counter-slot ABI.")
        self._counter_argument_names = (str(counter_argument),) if self._counter_slots else ()
        self._counter_values = None
        self._function_offset_specs = validate_function_offset_tables(
            self.codegen.get("function_offset_tables", ()),
            existing_names=(*expected, *(view["name"] for view in self._source_root_views),
                            "device_dptr", *self._context_argument_names,
                            *self._counter_argument_names, *descriptor_names),
        )
        expected_codegen_signature = (
            *source_roots,
            *(str(view["name"]) for view in self._source_root_views),
            *self._context_argument_names,
            *self._counter_argument_names,
            *descriptor_names,
            *(spec["name"] for spec in self._function_offset_specs),
            *self._runtime_dim_names.values(),
        )
        codegen_signature = tuple(
            str(value) for value in self.codegen.get(
                "signature_arguments", expected_codegen_signature
            )
        )
        if codegen_signature != expected_codegen_signature:
            raise ArtifactError(
                "TIR generated signature does not match runtime roots and "
                "host tensor descriptors and function offset tables."
            )
        external_names = {str(value["name"]) for value in arguments}
        descriptor_base = (
            len(source_roots) + len(self._source_root_views)
            + len(self._context_argument_names) + len(self._counter_argument_names)
        )
        self._dynamic_descriptor_indices = tuple(
            index
            for index, spec in enumerate(self._descriptor_specs)
            if str(spec["source"]) in external_names
        )
        expected_dynamic = (
            *range(len(arguments)),
            *(
                descriptor_base + index
                for index in self._dynamic_descriptor_indices
            ),
            *range(len(expected_codegen_signature) - len(self._runtime_dim_names), len(expected_codegen_signature)),
        )
        dynamic = tuple(
            int(value)
            for value in self.codegen.get("dynamic_argument_indices", ())
        )
        if dynamic != expected_dynamic:
            raise ArtifactError(
                "TIR call-graph dynamic arguments must be its external buffers "
                "followed by descriptors backed by those buffers."
            )

    @property
    def prepared(self) -> bool:
        return self._prepared is not None

    @property
    def external_arguments(self) -> tuple[Mapping[str, object], ...]:
        return tuple(self.runtime_binding["arguments"])


    def _active_extension(self):
        return getattr(self, "_execution_extension", None)

    def load(self, device: str = "cuda:0", *, shared_rdata=None, workspace=None) -> BaseCallGraphRuntime:
        """Load weights and scratch, optionally binding caller-owned invocation scratch.

        The caller must order all users of shared scratch on the same stream
        and keep inputs and outputs disjoint from that scratch.
        """
        extension = self._active_extension()
        if extension is not None:
            extension.validate_load_options(self, workspace=workspace)
        return self._load(device, shared_rdata=shared_rdata, workspace=workspace)

    def load_with_shared_rdata(self, device, shared_rdata):
        return self.load(device, shared_rdata=shared_rdata)

    @property
    def captured_graph_count(self) -> int:
        return len(self._step_graphs)

    def memory_pool(self, name):
        """Return the bound device byte view for a published runtime pool."""
        self._require_loaded()
        return self._pool_values[name]


    def close(self, *, synchronize=True):
        extension = self._active_extension()
        if extension is None:
            return super().close(synchronize=synchronize)
        return extension.close(self, super().close, synchronize=synchronize)


    def _prepare_backend(self, external_arguments) -> None:
        raise NotImplementedError

    def _launch_prepared(self, external_arguments, *, stream=None, dynamic_descriptors=()) -> None:
        raise NotImplementedError

    def _can_capture_backend(self) -> bool:
        return False

    def _release_backend(self) -> None:
        pass

    def _has_readonly_device_layout(self) -> bool:
        return False

    def _transform_readonly_pool(self, pool):
        return pool

    def bind_frozen_native(self, context) -> None:
        raise ArtifactError("Frozen native selection requires the normal TIR call-graph adapter.")

    def bind_diagnostic_resources(self, context) -> None:
        raise ArtifactError("This adapter does not support diagnostic resource contracts.")

    def _bind_frozen_native(self, context) -> None:
        self.bind_frozen_native(context)

    def _bind_diagnostic_resources(self, context) -> None:
        self.bind_diagnostic_resources(context)
