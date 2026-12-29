# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU host device validation and ISA contract enforcement for cpu-aarch64."""

from __future__ import annotations

import platform
from collections.abc import Mapping
from pathlib import Path

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.base import BaseDeviceHal


def cpu_host_isa() -> frozenset[str] | None:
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


def validate_cpu_execution_contract(codegen: Mapping[str, object] | object) -> None:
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
        host_isa = cpu_host_isa()
        missing = set(required_isa) if host_isa is None else set(required_isa) - host_isa
        if missing:
            raise RuntimeContractError(
                "CPU Artifact requires unsupported or undetectable host ISA features: "
                + ", ".join(sorted(missing))
            )


class CpuDeviceHal(BaseDeviceHal):
    platform = "cpu"
    device_type = "cpu"
    is_unified_memory = True

    def supports_target(self, target: str) -> bool:
        return target == "cpu-aarch64"

    def prepare_process_environment(self, target: str) -> None:
        pass

    def validate_device(self, torch, device, target) -> None:
        if torch.device(device).type != "cpu":
            raise RuntimeContractError(
                f"CPU artifact target {target!r} requires a CPU device, got {device!r}."
            )
        if platform.machine().lower() not in {"arm64", "aarch64"}:
            raise RuntimeContractError(
                f"CPU Artifact requires an aarch64 host, got {platform.machine()!r}."
            )

    def validate_execution_contract(self, codegen: Mapping[str, object]) -> None:
        validate_cpu_execution_contract(codegen)

    def validate_worker_count(self, manifest: Mapping[str, object], *, device: object, worker_count: object) -> None:
        from flagmega.errors import ArtifactError

        codegen = manifest.get("codegen")
        contract = codegen.get("cpu_execution") if isinstance(codegen, Mapping) else None
        maximum = contract.get("worker_count") if isinstance(contract, Mapping) else None
        if (
            device is None
            or not isinstance(contract, Mapping)
            or contract.get("execution_policy") != "cpu-worker/v1"
        ):
            raise ArtifactError("Runtime worker_count requires a loaded cpu-worker/v1 Artifact.")
        if type(worker_count) is not int or type(maximum) is not int or not 1 <= worker_count <= maximum:
            raise ArtifactError(
                f"Runtime worker_count must be between 1 and the Artifact maximum {maximum}."
            )

    def minimum_workspace_bytes(self, codegen) -> int:
        return 0
