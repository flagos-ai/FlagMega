# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verified artifact container descriptors shared by readers and format handlers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flagmega.abi.package.launch_attestation import VerifiedExecutionPackage
from flagmega.ir.schemas.shape_bucket import ShapeBucketSpec


@dataclass(frozen=True)
class VerifiedBucket:
    spec: ShapeBucketSpec
    manifest: dict[str, Any]
    module: Any
    package: VerifiedExecutionPackage | None


@dataclass(frozen=True)
class VerifiedMultiBucketPackage:
    abi: dict[str, Any]
    buckets: tuple[VerifiedBucket, ...]


@dataclass(frozen=True)
class VerifiedCppProgram:
    id: str
    tokens: int
    manifest: dict[str, Any]
    module: object


@dataclass(frozen=True)
class VerifiedCppProgramBundle:
    decode_id: str
    programs: tuple[VerifiedCppProgram, ...]


__all__ = [
    "VerifiedBucket",
    "VerifiedCppProgram",
    "VerifiedCppProgramBundle",
    "VerifiedMultiBucketPackage",
]
