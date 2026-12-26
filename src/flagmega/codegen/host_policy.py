# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read the versioned native host manifest and its build provenance."""

from __future__ import annotations

import os

from flagmega.abi.native.host_worker_policy import (
    HOST_EXECUTION_POLICY,
    HOST_WORKER_EXECUTION_POLICY,
    default_host_worker_count,
    validate_host_execution_policy,
)
from flagmega.abi.native.host_worker_policy import codegen_content_sha256 as codegen_content_sha256
from flagmega.abi.native.host_worker_policy import (
    validate_weight_quantization_contract as _validate_weight_quantization_contract,
)

CPU_EXECUTION_POLICY = HOST_EXECUTION_POLICY
CPU_WORKER_EXECUTION_POLICY = "cpu-worker/v1"

# The compiler family, contraction flag and BF16 dot path are part of the
# numerical contract baked into the artifact, so the verification lives here
# with the policy rather than in the codegen backend that produces it.
CPU_NUMERICS_FLAGS = ("-ffp-contract=off",)
CPU_COMPILER_FAMILIES = ("clang", "gcc")
CPU_HARDWARE_DOT = "hardware"
CPU_REFERENCE_DOT = "rno"
CPU_DOT_MODELS = (CPU_HARDWARE_DOT, CPU_REFERENCE_DOT)
CPU_NEON_RNO_DOT = "neon-rno"
CPU_SCALAR_RNO_DOT = "scalar"
CPU_SVE_RNO_DOT = "sve-bfdot-rno"
CPU_NEON_LANE_DOT = "neon-fmla"
CPU_SVE_LANE_DOT = "sve-bfdot"
CPU_BF16_DOTS = (
    CPU_NEON_RNO_DOT,
    CPU_SCALAR_RNO_DOT,
    CPU_SVE_RNO_DOT,
    CPU_NEON_LANE_DOT,
    CPU_SVE_LANE_DOT,
)
CPU_GENERIC_DOTS = (CPU_NEON_RNO_DOT, CPU_NEON_LANE_DOT)
# An SVE2/BF16 build without the SVE dot runs the NEON lane dot.
CPU_SVE_DOTS = (CPU_SCALAR_RNO_DOT, CPU_SVE_RNO_DOT, CPU_NEON_LANE_DOT, CPU_SVE_LANE_DOT)


# A host core count is the worker default: the GEMV kernels hand out row groups
# dynamically, so a big.LITTLE host is not held back by its little cores.
DEFAULT_CPU_EXECUTION_POLICY = CPU_WORKER_EXECUTION_POLICY


def default_cpu_worker_count() -> int:
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    return default_host_worker_count(count)


def validate_cpu_execution_policy(policy, worker_count):
    normalized = HOST_WORKER_EXECUTION_POLICY if policy == CPU_WORKER_EXECUTION_POLICY else policy
    if policy not in {CPU_EXECUTION_POLICY, CPU_WORKER_EXECUTION_POLICY}:
        raise ValueError(f"Unsupported CPU execution policy {policy!r}.")
    _, count = validate_host_execution_policy(normalized, worker_count)
    return policy, count


def validate_weight_quantization_contract(quantization, policy):
    normalized = HOST_WORKER_EXECUTION_POLICY if policy == CPU_WORKER_EXECUTION_POLICY else policy
    return _validate_weight_quantization_contract(quantization, normalized)
