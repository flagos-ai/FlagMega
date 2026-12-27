# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable tensor implementations and preferences."""

from __future__ import annotations

from flagmega.codegen.triton.implementation import TritonImplementation


def portable_tensor_transform_implementations() -> tuple[TritonImplementation, ...]:
    ordinary = tuple(
        TritonImplementation(
            f"tir.{family}.portable",
            family,
            "portable",
            {"elements_per_program": 128},
            {"indexing": "local"},
            facts={"portable_triton": True},
        ) for family in ("pad", "permute", "slice", "repack", "broadcast_to"))
    concat = tuple(
        TritonImplementation(
            f"tir.concat.portable{tile}",
            "concat",
            "portable",
            {"elements_per_program": tile},
            {"indexing": "local"},
            facts={"portable_triton": True},
        ) for tile in (128, 2048))
    return ordinary + concat


def portable_axis_reduction_implementations() -> tuple[TritonImplementation, ...]:
    """Tiled axis reductions, without a fixed maximum reduction extent."""
    return tuple(
        TritonImplementation(
            f"tir.{family}.portable",
            family,
            "portable",
            {"elements_per_program": 256},
            {"indexing": "local"},
            facts={"portable_triton": True},
        ) for family in ("softmax", "reduce_sum", "top_k", "l2_normalization"))


def portable_gather_implementations() -> tuple[TritonImplementation, ...]:
    """Owner-local runtime-index gathers over scalar (unpacked) elements."""
    return (TritonImplementation(
        "tir.gather.portable",
        "gather",
        "portable",
        {"elements_per_program": 128},
        {"indexing": "local"},
        facts={"portable_triton": True},
    ),)
