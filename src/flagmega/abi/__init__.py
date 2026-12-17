# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execution contracts shared by compiler and runtime."""

from flagmega.abi.call_abi import describe_function_call_abi
from flagmega.abi.cpp_program_abi import CPP_PACKAGE_DESCRIPTOR_SCHEMA, CPP_RENDERER_VERSION
from flagmega.abi.package_descriptor import (
    EXECUTION_PACKAGE_ABI_SCHEMA,
    TIR_PACKAGE_DESCRIPTOR_SCHEMA,
    ExecutionPackageDescriptor,
    describe_execution_package,
)
from flagmega.abi.resources import ReadonlyLayoutContract, ResourceContract, TargetCapabilitySnapshot
from flagmega.abi.runtime_binding import FUNCTION_RUNTIME_BINDING_SCHEMA, describe_function_runtime_binding
from flagmega.abi.schedule import FUNCTION_SCHEDULE_SCHEMA, describe_function_schedule

__all__ = [
    "CPP_PACKAGE_DESCRIPTOR_SCHEMA",
    "CPP_RENDERER_VERSION",
    "EXECUTION_PACKAGE_ABI_SCHEMA",
    "ExecutionPackageDescriptor",
    "FUNCTION_RUNTIME_BINDING_SCHEMA",
    "FUNCTION_SCHEDULE_SCHEMA",
    "ReadonlyLayoutContract",
    "ResourceContract",
    "TargetCapabilitySnapshot",
    "TIR_PACKAGE_DESCRIPTOR_SCHEMA",
    "describe_execution_package",
    "describe_function_call_abi",
    "describe_function_runtime_binding",
    "describe_function_schedule",
]
