# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Emit target-validated instruction and memory-policy fragments."""

from flagmega.contracts.hardware_model import HardwareModel


def require_feature(hardware: HardwareModel, feature: str) -> None:
    if not hardware.supports(feature):
        raise ValueError(f"{hardware.target_name} does not support {feature}.")


def dp4a(hardware: HardwareModel, left: str, right: str, accumulator: str) -> str:
    require_feature(hardware, "dp4a")
    instructions = {
        "nvidia": ("dp4a.s32.s32 $0, $1, $2, $3;", "=r,r,r,r"),
        "amd": ("v_dot4_i32_i8 $0, $1, $2, $3", "=v,v,v,v"),
    }
    instruction, constraints = instructions[hardware.vendor]
    return (
        f"tl.inline_asm_elementwise({instruction!r}, {constraints!r}, "
        f"[{left}, {right}, {accumulator}], dtype=tl.int32, is_pure=True, pack=1)"
    )


def mma(left: str, right: str, accumulator: str) -> str:
    return f'tl.dot({left}, {right}, {accumulator}, input_precision="ieee")'


def tma(hardware: HardwareModel, descriptor: str, offsets: tuple[str, ...]) -> str:
    require_feature(hardware, "tma")
    return f"{descriptor}.load([{', '.join(offsets)}])"


def pdl(hardware: HardwareModel, *, release: bool) -> str:
    require_feature(hardware, "pdl")
    instruction = "launch_dependents" if release else "wait"
    return (
        f'tl.inline_asm_elementwise("griddepcontrol.{instruction}; mov.u32 $0, 0;", '
        '"=r,~{memory}", [], dtype=tl.int32, is_pure=False, pack=1)'
    )


def cache_modifier(hardware: HardwareModel, policy: str) -> str:
    if policy == "normal":
        return ""
    if hardware.vendor != "nvidia":
        raise ValueError(f"{hardware.target_name} has no PTX eviction modifier.")
    if policy not in {"evict_first", "evict_last"}:
        raise ValueError(f"Unknown eviction policy {policy!r}.")
    return f", eviction_policy={policy!r}"
