# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

from flagmega.abi.platforms.tsingmicro.typed_pool_views import (
    collect_source_roots,
    materialize_source_roots,
)


def _binding():
    return {
        "pools": [{"name": "rdata", "storage": "rdata", "nbytes": 32}],
        "call_abi": {
            "kernel_calls": [
                {
                    "buffers": [
                        {"runtime_argument": "rdata", "abi": {
                            "storage": "rdata", "pooled": True, "scalar_dtype": "bfloat16",
                        }},
                    ],
                },
            ],
        },
    }


def test_collects_and_materializes_typed_roots():
    views = collect_source_roots({"main": _binding()})
    assert len(views) == 1
    assert views[0]["name"] == "rdata__bfloat16"
    assert views[0]["itemsize"] == 2
    pool = torch.arange(32, dtype=torch.uint8)
    alias = materialize_source_roots(torch, {"rdata": pool}, views)[0]
    assert alias.dtype == torch.bfloat16
    assert alias.data_ptr() == pool.data_ptr()
    assert alias.numel() == 16
