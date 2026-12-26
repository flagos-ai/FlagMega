# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host worker teams and native weight execution contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

from flagmega.weight_quantization import INT8_WEIGHT_QUANTIZATION

HOST_EXECUTION_POLICY = "emulated-grid/v1"
HOST_WORKER_EXECUTION_POLICY = "host-worker/v1"
HOST_MAX_WORKER_COUNT = 1024
DEFAULT_HOST_EXECUTION_POLICY = HOST_WORKER_EXECUTION_POLICY


def default_host_worker_count(available_workers: int) -> int:
    return max(1, min(available_workers, HOST_MAX_WORKER_COUNT))


def validate_host_execution_policy(
    policy: str, worker_count: int | None
) -> tuple[str, int]:
    if policy not in {HOST_EXECUTION_POLICY, HOST_WORKER_EXECUTION_POLICY}:
        raise ValueError(f"Unsupported host execution policy {policy!r}.")
    if policy == HOST_EXECUTION_POLICY:
        if worker_count not in (None, 0):
            raise ValueError("worker_count requires execution_policy='host-worker/v1'.")
        return policy, 0
    if worker_count is None:
        worker_count = 1
    if type(worker_count) is not int or not 1 <= worker_count <= HOST_MAX_WORKER_COUNT:
        raise ValueError(
            f"worker_count must be an integer between 1 and {HOST_MAX_WORKER_COUNT}."
        )
    return policy, worker_count


def validate_weight_quantization_contract(
    quantization: object, policy: str
) -> str | None:
    """Return the declared weight quantization, checked against the policy."""

    if quantization in (None, "bf16"):
        return None
    if quantization != INT8_WEIGHT_QUANTIZATION:
        raise ValueError(f"Unsupported weight quantization {quantization!r}.")
    if policy != HOST_WORKER_EXECUTION_POLICY:
        raise ValueError("int8 weights require the host-worker/v1 execution policy.")
    return INT8_WEIGHT_QUANTIZATION


def codegen_content_sha256(codegen: Mapping[str, object]) -> str:
    stable = {
        key: value for key, value in codegen.items()
        if key != "codegen_content_sha256"
    }
    provenance = codegen.get("build_provenance")
    if isinstance(provenance, Mapping):
        stable["build_provenance"] = {
            key: value for key, value in provenance.items()
            if key not in {
                "started_UTC", "completed_UTC", "stdout", "stderr",
                "actual_exit_code",
            }
        }
    encoded = json.dumps(
        stable, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
