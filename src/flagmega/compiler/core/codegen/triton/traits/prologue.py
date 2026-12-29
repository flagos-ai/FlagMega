# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prologue fragments over masked tiles of logical tensor rows."""


def rms_norm(value: str, weight: str, width: int, epsilon: float, dtype: str, *, mask: str, bias: float = 0) -> str:
    squares = f"tl.where({mask}, {value}.to(tl.float32) * {value}.to(tl.float32), 0.0)"
    inv = f"tl.rsqrt(tl.sum({squares}, axis=-1) / {width} + {epsilon!r})"
    return f"({value}.to(tl.float32) * {inv}).to({dtype}) * ({weight} + {bias!r})"


def residual_add(value: str, residual: str) -> str:
    return f"({value} + {residual})"


def dynamic_q8_quant(value: str, width: int) -> tuple[str, ...]:
    """Produce a vector of signed codes and one FP32 scale per 32 lanes."""
    return (
        f"groups = tl.reshape({value}.to(tl.float32), ({width // 32}, 32))",
        "scale = tl.max(tl.abs(groups), axis=1) / 127.0",
        "normalized = groups / tl.where(scale > 0.0, scale, 1.0)[:, None]",
        "magnitude = tl.minimum(tl.floor(tl.abs(normalized) + 0.5), 127)",
        "codes = (magnitude * tl.where(normalized < 0, -1, 1)).to(tl.int8)",
    )


def rope(value: str, paired: str, cos: str, sin: str, sign: str) -> str:
    return f"({value} * {cos} + {sign} * {paired} * {sin})"
