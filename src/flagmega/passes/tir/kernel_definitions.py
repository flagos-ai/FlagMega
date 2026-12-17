# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Intern selected kernel contracts without executable function boundaries."""

from __future__ import annotations

from dataclasses import dataclass

from flagmega.ir.model import IRModule
from flagmega.abi.kernel_materialization import (
    materialize_kernel_definitions as materialize_kernel_definitions,
    _native_formal_alignment as _native_formal_alignment,
    _kernel_definition as _kernel_definition,
    _parameter_role as _parameter_role,
    _result_fields as _result_fields,
    _existing_kernel_identity as _existing_kernel_identity,
    _workspace_requirement as _workspace_requirement,
    _parameter_info as _parameter_info,
    _physical_memory_effect as _physical_memory_effect,
    _implementation_memory_effect as _implementation_memory_effect,
    _result_memory_effect as _result_memory_effect,
    _unique_parameter_names as _unique_parameter_names,
    _inplace_alias_candidates as _inplace_alias_candidates,
)


@dataclass(frozen=True)
class MaterializeKernelDefinitionsPass:
    name: str = "MaterializeKernelDefinitions"
    preserves: frozenset[str] = frozenset()

    def run(self, module: IRModule) -> IRModule:
        return materialize_kernel_definitions(module)


__all__ = ["MaterializeKernelDefinitionsPass", "materialize_kernel_definitions"]
