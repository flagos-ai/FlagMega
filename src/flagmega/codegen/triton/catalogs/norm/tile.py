# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Norm implementation descriptors for the portable catalog."""

from flagmega.codegen.triton.catalogs.specification import _implementation


def tile_implementations():
    return (
        _implementation(
            "tir.rms_norm.local",
            "rms_norm",
            "local",
            {"block_size": 128},
            contract={"schedule": "local", "fuse_consumer": False},
            facts={"portable_triton": True},
        ),
    )
