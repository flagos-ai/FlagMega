# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""An ordered projection cannot turn into independently summed K shards."""

import pytest

from flagmega.errors import IRSchemaError
from flagmega.ir.ops.math.matmul import MatMul


def test_default_reduction_order_keeps_existing_ir_canonical():
    assert "reduction_order" not in MatMul.normalize_attrs({})
    assert "reduction_order" not in MatMul.normalize_attrs({"reduction_order": "relaxed"})


@pytest.mark.parametrize("order", [None, "simt", "mma", 16, True])
def test_unknown_reduction_order_is_rejected(order):
    with pytest.raises(IRSchemaError, match="reduction_order"):
        MatMul.normalize_attrs({"reduction_order": order})
