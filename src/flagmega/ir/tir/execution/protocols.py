# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Extension points for verifying target-owned heterogeneous execution."""

from collections.abc import Callable
from dataclasses import dataclass

from flagmega.ir.core.model import IRModule
from flagmega.ir.tir.heterogeneous import HeterogeneousPlan, HeterogeneousProgram


@dataclass(frozen=True)
class ExecutionProtocol:
    verify_plan: Callable[[IRModule], None] | None = None
    verify_program: Callable[[IRModule, HeterogeneousProgram, HeterogeneousPlan], None] | None = None
    source_metadata: tuple[str, ...] = ()


_protocols: dict[str, ExecutionProtocol] = {}


def register_execution_protocol(name: str, protocol: ExecutionProtocol) -> None:
    if name in _protocols:
        raise ValueError(f"Execution protocol {name!r} is already registered.")
    _protocols[name] = protocol


def execution_protocol(name: str) -> ExecutionProtocol | None:
    return _protocols.get(name)
