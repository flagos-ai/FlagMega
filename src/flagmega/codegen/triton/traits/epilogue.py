# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Post-accumulation snippets with explicit arithmetic and reduction axes."""

from .prologue import dynamic_q8_quant, residual_add


def bias(value: str, offset: str) -> str:
    return residual_add(value, offset)


def silu(value: str) -> str:
    return f"({value} * tl.sigmoid({value}))"


def gelu(value: str, *, approximate: bool = False) -> str:
    if approximate:
        return f"(0.5 * {value} * (1.0 + tl.extra.libdevice.tanh(0.7978845608 * ({value} + 0.044715 * {value}**3))))"
    return f"(0.5 * {value} * (1.0 + tl.erf({value} * 0.7071067811865476)))"


def swiglu(gate: str, up: str) -> str:
    return f"({silu(gate)} * {up})"


def rms_stats(value: str, *, axis: int = -1) -> str:
    return f"tl.sum({value}.to(tl.float32) * {value}.to(tl.float32), axis={axis})"


def requant(value: str, width: int) -> tuple[str, ...]:
    return dynamic_q8_quant(value, width)


def argmax(value: str, *, axis: int = -1) -> str:
    return f"tl.argmax({value}, axis={axis}, tie_break_left=True)"
