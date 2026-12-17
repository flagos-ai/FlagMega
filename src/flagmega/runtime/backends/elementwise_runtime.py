# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Runtime for legacy generated elementwise kernels."""

from __future__ import annotations
from collections.abc import Mapping
from pathlib import Path
from flagmega.errors import RuntimeContractError
from flagmega.ir import TensorType, logical_type
from flagmega.runtime.hal import builtin_device_hal
from flagmega.runtime.prepared import prepare_jit_kernel
from flagmega.runtime.lifecycle import RuntimeModule
from flagmega.runtime.tensor_abi import (
    _resolve_runtime_device,
    _torch,
)
from flagmega.runtime.backends.triton_runtime import (
    _requires_grid_wide_sync,
)


class GeneratedElementwiseModule(RuntimeModule):

    def __init__(self, artifact: Path, manifest: dict[str, object], ir_module, kernel, *, hal=None, package_descriptor=None) -> None:
        super().__init__()
        self.artifact = artifact
        self.manifest = manifest
        self.ir_module = ir_module
        self.kernel = kernel
        self.hal = hal or builtin_device_hal(str(manifest.get("target") or ""))
        self.codegen = manifest["codegen"]
        self._prepared = None
        self.prepare_count = 0
        function = ir_module.function_map[ir_module.entry]
        self._input_types = tuple(
            logical_type(ir_module.node_map[node_id].type)
            for node_id in function.parameters
        )
        self._output_type = logical_type(ir_module.node_map[function.outputs[0]].type)

    @property
    def prepare_arguments(self) -> tuple[Mapping[str, object], ...]:
        """One input slot per entry parameter; the adapter owns the output."""
        function = self.ir_module.function_map[self.ir_module.entry]
        return tuple(
            {"name": str(value), "buffer": str(value)}
            for value in function.parameters
        )

    @property
    def prepared(self) -> bool:
        return self._prepared is not None

    @property
    def resource_report(self):
        return None if self._prepared is None else self._prepared.resource_report

    def load(self, device: str = "cuda:0") -> GeneratedElementwiseModule:
        torch = _torch()
        target = str(self.manifest.get("target") or "")
        self.hal.prepare_process_environment(target)
        self.hal.validate_device(torch, device, target)
        device = _resolve_runtime_device(torch, device)
        self._mark_loaded(device)
        return self

    def prepare(self, *inputs, output=None) -> GeneratedElementwiseModule:
        torch = _torch()
        self._require_loaded()
        self._validate_inputs(inputs)
        if output is None:
            output = self._allocate_output(torch)
        self._validate_tensor("output", output, self._output_type)
        if str(output.device) != self._device:
            raise RuntimeContractError(f"Output must be on prepared device {self._device}, got {output.device}.")
        contract = self.hal.build_resource_contract(
            self.codegen, self.manifest.get("target"),
            requires_grid_wide_sync=_requires_grid_wide_sync(self.ir_module),
            device=self._device,
        )
        self._prepared = prepare_jit_kernel(
            self.kernel,
            (*inputs, output),
            tuple(int(value) for value in self.codegen["dynamic_argument_indices"]),
            grid=tuple(int(value) for value in self.codegen["grid"]),
            contract=contract,
            allocation_device=self._device,
            **self.hal.compilation_options(
                contract, self.manifest.get("target", ""),
            ),
        )
        self.prepare_count += 1
        self._mark_prepared()
        return self

    def run_into(self, output, *inputs, stream=None) -> None:
        self._require_prepared()
        if self._prepared is None:
            raise RuntimeContractError("Artifact must be prepared before run_into().")
        self._validate_inputs(inputs)
        self._validate_tensor("output", output, self._output_type)
        self._prepared.launch(*inputs, output, stream=stream)

    def run(self, *inputs, stream=None):
        torch = _torch()
        self._require_prepared()
        if self._prepared is None:
            raise RuntimeContractError("Artifact must be prepared before run().")
        self._validate_inputs(inputs)
        output = self._allocate_output(torch)
        self.run_into(output, *inputs, stream=stream)
        return output

    def _release_resources(self) -> None:
        self._prepared = None

    def _validate_inputs(self, inputs) -> None:
        if len(inputs) != len(self._input_types):
            raise RuntimeContractError(f"Artifact expects {len(self._input_types)} inputs, got {len(inputs)}.")
        for index, (value, value_type) in enumerate(zip(inputs, self._input_types)):
            self._validate_tensor(f"input {index}", value, value_type)
            if str(value.device) != self._device:
                raise RuntimeContractError(f"Input {index} must be on prepared device {self._device}, got {value.device}.")

    def _allocate_output(self, torch):
        if not isinstance(self._output_type, TensorType):
            raise RuntimeContractError("Elementwise output must have a TensorType ABI.")
        shape = tuple(int(dimension.value) for dimension in self._output_type.shape)
        dtype = {
            "uint8": torch.uint8,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[self._output_type.dtype.value]
        return torch.empty(shape, dtype=dtype, device=self._device)

    @staticmethod
    def _validate_tensor(name: str, value, value_type) -> None:
        torch = _torch()
        if not isinstance(value_type, TensorType) or not isinstance(value, torch.Tensor):
            raise RuntimeContractError(f"{name} must be a torch.Tensor matching a TensorType ABI.")
        shape = tuple(int(dimension.value) for dimension in value_type.shape)
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[value_type.dtype.value]
        if tuple(value.shape) != shape or value.dtype != dtype:
            raise RuntimeContractError(
                f"{name} must have shape {shape} and dtype {dtype}, got {tuple(value.shape)} and {value.dtype}.")
        if not value.is_contiguous():
            raise RuntimeContractError(f"{name} must be contiguous.")
        if value.data_ptr() % 16:
            raise RuntimeContractError(f"{name} must be at least 16-byte aligned.")


GeneratedAddModule = GeneratedElementwiseModule
