# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind, validate, and submit call graph arguments."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime

from collections.abc import Mapping

from flagmega.abi.package.runtime_binding import (
    DEVICE_CONTEXT_ARGUMENTS,
    DEVICE_CONTEXT_HANDLES,
)
from flagmega.errors import CodegenError, RuntimeContractError
from flagmega.ir import RefType, VectorType
from flagmega.runtime.core.scalar import validate_scalar_argument
from flagmega.runtime.core.shape_unification import evaluate_external_shape, resolve_runtime_dims
from flagmega.runtime.core.tensor_abi import _bind_ref_buffers, _torch
from flagmega.runtime.hal import (
    device_namespace,
    stream_handle,
    torch_stream,
)


class CallGraphDispatch:
    """Bind, validate, and submit call graph arguments."""

    def bind_inputs(self, inputs: Mapping[str, object]) -> tuple[object, ...]:
        """Expand named entry tensors and bound state objects into the flat input ABI."""
        bound_states = {}
        arguments = []
        for edge in self.external_arguments:
            if edge["role"] != "parameter":
                continue
            node = self.ir_module.node_map[edge["value"]]
            name = node.attrs.get("name", node.id)
            if name not in inputs:
                raise RuntimeContractError(f"Missing entry input {name!r}.")
            value = inputs[name]
            if isinstance(node.type, RefType):
                if node.id not in bound_states:
                    config = getattr(value, "config", None)
                    if getattr(config, "ref_type", None) != node.type or not hasattr(value, "tensor_fields"):
                        raise RuntimeContractError(f"Entry state {name!r} must match the compiled reference type.")
                    fields = value.tensor_fields()
                    buffers = tuple(dict(self.buffer_plan.function_map[self.ir_module.entry].parameters)[node.id])
                    bound_states[node.id] = _bind_ref_buffers(node.type, buffers, fields)
                value = bound_states[node.id][edge["buffer"]]
                if value is None:
                    raise RuntimeContractError(
                        f"Entry state {name!r} needs compact scheduler metadata from bind_batch.")
            arguments.append(value)
        return tuple(arguments)

    @property
    def prepare_arguments(self) -> tuple[Mapping[str, object], ...]:
        """The caller-owned values ``prepare`` takes positionally, in order.

        The raw bufferized ABI takes every published external buffer, entry
        outputs included: the caller owns their storage.  Convenience
        adapters that allocate their own outputs override this with the
        entry's inputs, so binding by the published buffers cannot pass a
        wider argument tuple than ``prepare`` accepts.
        """
        return self.external_arguments

    def prepare(self, *external_arguments) -> BaseCallGraphRuntime:

        self._prepare_external(tuple(external_arguments))
        return self

    def run_into(self, *external_arguments, stream=None) -> None:
        if self._runtime_dim_names and not self.prepared:
            with self._step_graph_lock:
                if not self.prepared:
                    self._prepare_external(external_arguments)
        self._launch_external(tuple(external_arguments), stream=stream)

    def run_range(self, start: int, stop: int, *external_arguments, stream=None) -> None:
        """Launch a half-open slice of prepared serial programs on ``stream``."""
        self._require_prepared()
        if (type(start) is not int or type(stop) is not int
                or start < 0 or stop < start or stop > len(self._prepared)):
            raise RuntimeContractError(
                f"Invalid program range [{start}, {stop}) for {len(self._prepared)} prepared programs."
            )
        if start == stop:
            return
        self._enqueue_external(tuple(external_arguments), stream=stream, kernel_indices=range(start, stop))

    def _prepare_bound(self, values_by_buffer: Mapping[str, object]) -> None:
        self._prepare_external(self._external_values(values_by_buffer))

    def _launch_bound(
        self,
        values_by_buffer: Mapping[str, object],
        *,
        stream=None,
    ) -> None:
        self._launch_external(
            self._external_values(values_by_buffer), stream=stream
        )

    def _launch_bound_eager(self, values_by_buffer: Mapping[str, object], *, stream=None) -> None:
        self._launch_external_eager(self._external_values(values_by_buffer), stream=stream)

    def _external_values(
        self, values_by_buffer: Mapping[str, object]
    ) -> tuple[object, ...]:
        values: list[object] = []
        for argument in self.external_arguments:
            buffer = str(argument["buffer"])
            try:
                values.append(values_by_buffer[buffer])
            except KeyError as error:
                raise RuntimeContractError(
                    f"Runtime adapter did not bind external buffer {buffer!r}."
                ) from error
        return tuple(values)

    def _prepare_external(self, external_arguments: tuple[object, ...]) -> None:
        extension = self._active_extension()
        if extension is None:
            self._prepare_backend(external_arguments)
            return
        extension.prepare(self, external_arguments)

    def _launch_external_eager(self, external_arguments: tuple[object, ...], *, stream=None) -> None:
        # C++ and custom adapters can override the launch hook with the older signature.
        from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime

        launch = self._launch_external
        if getattr(launch, "__func__", None) is BaseCallGraphRuntime._launch_external:
            launch(external_arguments, stream=stream, capture_graph=False)
        else:
            super()._launch_external_eager(external_arguments, stream=stream)

    def _launch_external(
        self, external_arguments: tuple[object, ...], *, stream=None, capture_graph=True
    ) -> None:
        extension = self._active_extension()
        if extension is not None:
            extension.launch(self, external_arguments, stream=stream, capture_graph=capture_graph)
            return
        if capture_graph and self._step_graph_compatible and self._replay_step_graph(external_arguments, stream):
            return
        self._enqueue_external(external_arguments, stream=stream)

    @staticmethod
    def _step_graph_key(torch, stream, arguments):
        keys = []
        for value in arguments:
            if isinstance(value, torch.Tensor):
                key = (value.data_ptr(), value.dtype, tuple(value.shape), tuple(value.stride()))
            elif callable(getattr(value, "data_ptr", None)) and hasattr(value, "dtype"):
                key = (value.data_ptr(), value.dtype)
            else:
                key = (type(value), repr(value))
            keys.append(key)
        return stream_handle(stream), tuple(keys)

    def _enqueue_external(
        self, external_arguments: tuple[object, ...], *, stream=None, dynamic_descriptors=None,
        kernel_indices=None,
    ) -> None:
        self._require_prepared()
        extension = self._active_extension()
        runtime_dims = (
            self._runtime_dims_for_arguments(external_arguments)
            if extension is not None and extension.skip_validation_on_enqueue(self)
            else self._validate_external_arguments(external_arguments)
        )
        if dynamic_descriptors is None:
            dynamic_descriptors = self._materialize_dynamic_tensor_descriptors(external_arguments)
            if dynamic_descriptors:
                torch = _torch()
                namespace = device_namespace(torch, self._device)
                for descriptor in dynamic_descriptors:
                    if isinstance(descriptor, torch.Tensor) and namespace is not None:
                        # The cache can evict this device table before an eager
                        # launch on a different stream has finished using it.
                        caller = torch_stream(namespace, self._device, stream)
                        descriptor.record_stream(caller)
        options = {"runtime_dims": runtime_dims} if runtime_dims else {}
        if kernel_indices is not None:
            options["kernel_indices"] = kernel_indices
        self._sync_function_offset_tables(runtime_dims)
        self._launch_prepared(external_arguments, stream=stream, dynamic_descriptors=dynamic_descriptors, **options)

    def _sync_function_offset_tables(self, runtime_dims) -> None:
        if not runtime_dims or not self._function_offset_affine:
            return
        torch = _torch()
        for index, affine in enumerate(self._function_offset_affine):
            if affine is None:
                continue
            base, stride, symbol = affine
            if symbol not in runtime_dims:
                continue
            dim_val = int(runtime_dims[symbol])
            if self._function_offset_last_dims[index] != dim_val:
                torch.add(base, stride, alpha=dim_val, out=self._function_offset_values[index])
                self._function_offset_last_dims[index] = dim_val

    def _materialize_dynamic_tensor_descriptors(self, external_arguments):
        if not self._dynamic_descriptor_indices:
            return ()
        # Pool-backed descriptors stay bound to the prepared kernels.
        specs = tuple(self._descriptor_specs[index] for index in self._dynamic_descriptor_indices)
        return self._materialize_tensor_descriptors(external_arguments, descriptor_specs=specs)

    def _materialize_tensor_descriptors(
        self, external_arguments: tuple[object, ...], *,
        descriptor_specs: tuple[Mapping[str, object], ...] | None = None,
    ) -> tuple[object, ...]:
        specs = self._descriptor_specs if descriptor_specs is None else descriptor_specs
        if not specs:
            return ()
        sources = {
            str(descriptor["name"]): value
            for descriptor, value in zip(
                self.external_arguments, external_arguments, strict=True
            )
        }
        sources.update(self._pool_values)
        return self._tensor_descriptors.materialize_many(
            str(self.codegen["symbol"]),
            specs,
            sources,
        )

    def _resolve_runtime_dims(self, bound_tensors_by_arg) -> dict[str, int]:
        return resolve_runtime_dims(
            ((edge, shape, self.buffer_plan.buffer_map[edge["buffer"]].dtype)
             for edge, shape in self._external_shapes),
            bound_tensors_by_arg,
            {symbol: self.runtime_binding["dim_bounds"][symbol] for symbol in self._runtime_dim_names},
        )

    def _runtime_dims_for_arguments(self, external_arguments):
        if not self._runtime_dim_names:
            return {}
        return self._resolve_runtime_dims({
            arg["name"]: value for arg, value in zip(self.external_arguments, external_arguments, strict=True)
            if arg.get("runtime_value_kind") != "scalar"
        })

    def _validate_external_arguments(
        self, external_arguments: tuple[object, ...]
    ) -> dict[str, int]:
        if len(external_arguments) != len(self.external_arguments):
            raise RuntimeContractError(
                f"TIR entry expects {len(self.external_arguments)} external "
                f"buffers, got {len(external_arguments)}."
            )
        torch = _torch()
        extension = self._active_extension()
        spans = []
        for index, (descriptor, value) in enumerate(zip(self.external_arguments, external_arguments, strict=True)):
            if descriptor.get("runtime_value_kind") == "scalar":
                validate_scalar_argument(str(descriptor["buffer"]), value, str(descriptor["scalar_dtype"]))
                continue
            if not isinstance(value, torch.Tensor):
                raise RuntimeContractError(
                    f"TIR external buffer {descriptor['buffer']!r} must be a torch.Tensor."
                )
            if str(value.device) != self._device or not value.is_contiguous():
                raise RuntimeContractError(
                    f"TIR external buffer {descriptor['buffer']!r} must be contiguous "
                    f"and on {self._device}."
                )
            if extension is not None:
                extension.validate_external_argument(self, index, descriptor, value, spans)
        if extension is not None:
            extension.finalize_external_validation(self, spans)
        return self._runtime_dims_for_arguments(external_arguments)

    def run(self, *external_arguments, stream=None):
        """For dynamic entries, allocate and return the outputs when given inputs alone."""
        if not self._runtime_dim_names or len(external_arguments) == len(self.external_arguments):
            return self.run_into(*external_arguments, stream=stream)
        inputs = tuple(arg for arg in self.external_arguments if arg["role"] == "parameter")
        if len(inputs) != len(external_arguments):
            raise RuntimeContractError(f"TIR entry expects {len(inputs)} inputs, got {len(external_arguments)}.")
        self._require_loaded()
        values = {arg["name"]: value for arg, value in zip(inputs, external_arguments, strict=True)}
        dims = self._resolve_runtime_dims(values)
        outputs = []
        for arg in self.external_arguments:
            if arg["role"] != "result":
                continue
            output = self._allocate_runtime_output(arg["name"], dims)
            values[arg["name"]] = output
            outputs.append(output)
        self.run_into(*(values[arg["name"]] for arg in self.external_arguments), stream=stream)
        return tuple(outputs)

    def _allocate_runtime_output(self, name, dims):
        edge, shape = next((edge, shape) for edge, shape in self._external_shapes if edge["name"] == name)
        extents = evaluate_external_shape(edge, shape, dims)
        dtype = self.buffer_plan.buffer_map[edge["buffer"]].dtype
        if isinstance(dtype, VectorType):
            extents += dtype.lanes
            dtype = dtype.elem_type
        torch = _torch()
        return torch.empty(extents, dtype=getattr(torch, dtype.value), device=self._device)

    def _prepare_runtime_arguments(self, external_arguments):
        self._require_loaded()
        dims = self._validate_external_arguments(external_arguments)
        # All caller-owned tensors (including adapter-created outputs and
        # state) must exist before FlagCX registers its symmetric window.
        # FlagCX's registration changes the CUDA allocation state and a later
        # cudaMalloc may return ``cudaErrorInvalidValue``.  Initialize the
        # static device context at the ABI boundary, after those tensors have
        # been materialized but before kernel preparation consumes its dptr.
        if self._needs_device_dptr and self._device_dptr is None:
            self._initialize_device_context(_torch(), self._device)
        typed_pool_names = {str(view["pool_name"]) for view in getattr(self, "_source_root_views", ())}
        pool_arguments = tuple(
            self._pool_values[str(pool["name"])]
            for pool in self.runtime_binding["pools"]
            if str(pool["name"]) not in typed_pool_names
        )
        typed_pool_arguments = ()
        source_root_views = getattr(self, "_source_root_views", ())
        if source_root_views:
            try:
                typed_pool_arguments = self._device_hal.materialize_source_roots(
                    _torch(), self._pool_values, source_root_views,
                )
            except (CodegenError, RuntimeError, TypeError, ValueError) as error:
                raise RuntimeContractError(f"Could not materialize source root views: {error}") from error
        if self.codegen.get("q8_schedule", {}).get("resolved") == "vectorized":
            # Named offsets and lengths are verified from final IR at reload.
            # Confirm the alignment premise at the prepared device bases.
            for pool in ("rdata", "block_local_data", "workspace"):
                allocation = self._pool_values.get(pool)
                if allocation is not None and allocation.data_ptr() % 16:
                    raise RuntimeContractError(f"Vectorized Q8_0 requires a 16-byte aligned {pool} pool.")
        descriptors = self._materialize_tensor_descriptors(
            external_arguments
        )
        arguments = (*external_arguments, *pool_arguments, *typed_pool_arguments)
        if self._needs_device_dptr:
            if self._device_dptr is None:
                raise RuntimeContractError(
                    "Chip/node launch requires an initialized distributed device context."
                )
            context_arguments = (self._device_dptr,)
            if self._context_argument_names in (DEVICE_CONTEXT_HANDLES, DEVICE_CONTEXT_ARGUMENTS):
                # Match the memory/communicator indices read by TLE device ops.
                context_arguments = (int(self._device_dptr[0]), int(self._device_dptr[1]))
                if self._context_argument_names == DEVICE_CONTEXT_ARGUMENTS:
                    # Injection changes the compiled entry and launcher ABI.
                    # Keep that decision in the specialization key even though
                    # process-local handle addresses remain runtime data.
                    context_arguments = (*context_arguments, bool(self._device_dptr.is_lite_mode))
            arguments = (*arguments, *context_arguments)
        if self._counter_values is not None:
            # The kernel's counter contract starts from zero at each prepare.
            self._counter_values.zero_()
            arguments = (*arguments, self._counter_values)
        self._sync_function_offset_tables(dims)
        arguments = (*arguments, *descriptors, *self._function_offset_values)
        if dims:
            arguments += tuple(dims[symbol] for symbol in self._runtime_dim_names)
        return arguments
