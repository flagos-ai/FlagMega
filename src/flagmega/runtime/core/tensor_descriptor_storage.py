# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate tensor map layouts and construct typed storage views."""

from __future__ import annotations

from flagmega.errors import RuntimeContractError


def _require_exact_fields(value, expected, owner):
    fields = frozenset(value)
    if fields != expected:
        raise RuntimeContractError(
            f"{owner} fields differ: missing={sorted(expected - fields)}, "
            f"unexpected={sorted(fields - expected)}."
        )

def _validate_device_encoding(spec):
    block = spec.get("block_shape", ())
    box = spec.get("box_shape", ())
    swizzle = spec.get("swizzle_mode")
    if (not isinstance(block, (tuple, list)) or not block
            or not isinstance(box, (tuple, list)) or len(box) != len(block)
            or isinstance(swizzle, bool) or not isinstance(swizzle, int)
            or swizzle not in range(4)
            or any(isinstance(value, bool) or not isinstance(value, int)
                   or value <= 0 or value & (value - 1) for value in (*block, *box))):
        raise RuntimeContractError("Device tensor-map block/box/swizzle is invalid.")
    expected = tuple(min(value, 256) for value in block)
    if swizzle:
        item_size = _dtype_item_size(str(spec["dtype"]))
        width = (0, 32, 64, 128)[swizzle] // item_size
        if block[-1] < width:
            raise RuntimeContractError("Device tensor-map swizzle exceeds its tile.")
        expected = (*expected[:-1], width)
    if tuple(box) != expected:
        raise RuntimeContractError(
            f"Device tensor-map box {tuple(box)} does not match its tile: {expected}."
        )

def _torch_dtype(dtype: str):
    import torch

    values = {
        "uint8": torch.uint8,
        "uint16": getattr(torch, "uint16", None),
        "uint32": getattr(torch, "uint32", None),
        "int32": torch.int32,
        "uint64": getattr(torch, "uint64", None),
        "int64": torch.int64,
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
        "bfloat16": torch.bfloat16,
        "float8_e4m3fn": getattr(torch, "float8_e4m3fn", None),
        "float8e4m3fn": getattr(torch, "float8_e4m3fn", None),
        "float8_e5m2": getattr(torch, "float8_e5m2", None),
        "float8e5m2": getattr(torch, "float8_e5m2", None),
    }
    try:
        result = values[dtype]
    except KeyError as error:
        raise RuntimeContractError(
            f"Unsupported tensor descriptor dtype {dtype!r}."
        ) from error
    if result is None:
        raise RuntimeContractError(
            f"Installed torch does not support tensor descriptor dtype {dtype!r}."
        )
    return result

def _dtype_item_size(dtype: str) -> int:
    import torch

    return torch.empty((), dtype=_torch_dtype(dtype)).element_size()

def _view_typed_buffer(storage, offset_bytes: int, size_bytes: int, dtype: str):
    import torch

    if not isinstance(storage, torch.Tensor) or not storage.is_contiguous():
        raise RuntimeContractError(
            "Tensor descriptor storage must be a contiguous torch.Tensor."
        )
    torch_dtype = _torch_dtype(dtype)
    item_size = torch.empty((), dtype=torch_dtype).element_size()
    if offset_bytes % item_size or size_bytes % item_size:
        raise RuntimeContractError(
            "Tensor descriptor byte view is not aligned to its element type."
        )
    byte_storage = storage.reshape(-1).view(torch.uint8).reshape(-1)
    end = offset_bytes + size_bytes
    if end > byte_storage.numel():
        raise RuntimeContractError(
            f"Tensor descriptor byte view [{offset_bytes}, {end}) exceeds "
            f"storage size {byte_storage.numel()}."
        )
    return byte_storage.narrow(0, offset_bytes, size_bytes).view(torch_dtype)
