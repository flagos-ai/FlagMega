# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validators for target-owned signatures on explicit TIR kernels."""

from collections.abc import Callable
from dataclasses import dataclass

from flagmega.ir.core.model import IRModule, Node


@dataclass(frozen=True)
class NativeKernelContract:
    verify: Callable[[Node, IRModule], None]
    evaluate: Callable | None = None


_contracts: dict[str, NativeKernelContract] = {}
_loader: Callable[[str], NativeKernelContract | None] | None = None


def register_native_kernel_contract(names: tuple[str, ...], contract: NativeKernelContract) -> None:
    for name in names:
        if name in _contracts:
            raise ValueError(f"Native kernel {name!r} already has a signature.")
        _contracts[name] = contract


def register_native_kernel_loader(loader: Callable[[str], NativeKernelContract | None]) -> None:
    global _loader
    _loader = loader


def native_kernel_contract(name: str) -> NativeKernelContract | None:
    contract = _contracts.get(name)
    return _loader(name) if contract is None and _loader is not None else contract
