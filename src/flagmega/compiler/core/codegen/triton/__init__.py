# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton package renderer."""

from flagmega.abi.package.call_abi import (
    CALL_ABI_SCHEMA,
    FUNCTION_CALL_ABI_SCHEMA,
    LOCAL_BUFFER_ABI_SCHEMA,
    describe_function_call_abi,
    describe_kernel_call_abis,
    describe_local_buffer_abi,
)
from flagmega.abi.package.distributed_abi import (
    DistributedBufferABI,
    KernelExecutionKind,
    distributed_buffer_abi,
    kernel_execution_kind,
)
from flagmega.abi.package.runtime_binding import FUNCTION_RUNTIME_BINDING_SCHEMA, describe_function_runtime_binding
from flagmega.abi.programs.schedule import FUNCTION_SCHEDULE_SCHEMA, describe_function_schedule
from flagmega.compiler.core.codegen.categories import register_declared_families_loader
from flagmega.compiler.core.codegen.package_diagnostics import dump_schedules as dump_schedules
from flagmega.compiler.core.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_buffer_pointer,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
    emit_owner_base,
    emit_storage_pointer,
)
from flagmega.compiler.core.codegen.triton.programs.function_call import (
    emit_function_call_arguments,
)
from flagmega.compiler.core.codegen.triton.registry import PackageRendererRegistry, PackageRendererSpec
from flagmega.compiler.core.codegen.triton.renderer import render_triton_package, renderer_registry
from flagmega.compiler.core.codegen.triton.templates import (
    KernelTemplateSpec,
    RenderedKernelTemplate,
    TritonTemplateRegistry,
)
from flagmega.compiler.core.codegen.triton.tir_package import (
    TIR_PACKAGE_DESCRIPTOR_SCHEMA,
    describe_tir_package,
    render_tir_package,
)


def _load_triton_declared_families() -> None:
    from flagmega.compiler.core.codegen.triton.programs import call_render_registry as _  # noqa: F401


register_declared_families_loader(_load_triton_declared_families)

__all__ = [
    "KernelTemplateSpec",
    "CALL_ABI_SCHEMA",
    "DistributedBufferABI",
    "FUNCTION_CALL_ABI_SCHEMA",
    "FUNCTION_RUNTIME_BINDING_SCHEMA",
    "FUNCTION_SCHEDULE_SCHEMA",
    "KernelExecutionKind",
    "LOCAL_BUFFER_ABI_SCHEMA",
    "PackageRendererRegistry",
    "PackageRendererSpec",
    "RenderedKernelTemplate",
    "TritonTemplateRegistry",
    "TIR_PACKAGE_DESCRIPTOR_SCHEMA",
    "describe_function_call_abi",
    "describe_function_runtime_binding",
    "describe_function_schedule",
    "describe_kernel_call_abis",
    "describe_local_buffer_abi",
    "describe_tir_package",
    "emit_active_extent",
    "emit_buffer_pointer",
    "emit_global_scalar_offset",
    "emit_function_call_arguments",
    "emit_local_scalar_offset",
    "emit_logical_coordinate",
    "emit_owner_base",
    "emit_storage_pointer",
    "distributed_buffer_abi",
    "kernel_execution_kind",
    "render_tir_package",
    "render_triton_package",
    "renderer_registry",
]
