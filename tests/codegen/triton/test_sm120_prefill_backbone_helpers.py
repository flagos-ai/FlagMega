# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for SM120 prefill Q6_K row-INT8 geometry and NVFP4 grouped tiles."""

import pytest

from flagmega.abi.programs.prefill_projection import (
    Q6_K_UNPACK_ROWS,
    q6_k_affine_projection,
    q6_k_prefill_tile,
    q6_k_unpack_tasks,
)


@pytest.mark.parametrize(
    ("width", "k"),
    [(12352, 2048), (12288, 2048), (9856, 2048), (9216, 2048), (2048, 4096)],
)
def test_q6_k_row_int8_geometry_and_unpack_coverage(width, k):
    assert q6_k_affine_projection(width, k, False)
    assert not q6_k_affine_projection(width, k, True)
    assert q6_k_prefill_tile(width, k, False) == (128, 128, 128)
    row_batch = (Q6_K_UNPACK_ROWS * 256) // k
    assert (Q6_K_UNPACK_ROWS * 256) % k == 0
    weight_tasks = -(-width // Q6_K_UNPACK_ROWS) * (k // 256)
    assert weight_tasks == -(-width // row_batch)
    max_tokens = 2048
    total_tasks = q6_k_unpack_tasks(max_tokens, width, k, False)
    assert total_tasks - weight_tasks >= max_tokens
