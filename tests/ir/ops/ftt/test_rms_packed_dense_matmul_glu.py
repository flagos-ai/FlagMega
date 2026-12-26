# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit RMS/BF16/packed-GLU semantics (an extension, not an old-op bug)."""

import pytest
import torch

from flagmega import ir as fm
from flagmega.errors import IRSchemaError
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.ops.core import get_definition


def _arguments(k=128, n=64):
    return tuple(
        fm.Node(name, 'builtin.var', (), ty, attrs={'name': name}) for name, ty in (
            ('raw', fm.tensor_type('float32', (1, k))),
            ('scale', fm.tensor_type('bfloat16', (k, ))),
            ('bias', fm.tensor_type('bfloat16', (k, ))),
            ('gate_weight', fm.tensor_type('bfloat16', (k // 16, n // 8, 2, 64))),
            ('up_weight', fm.tensor_type('bfloat16', (k // 16, n // 8, 2, 64))),
        ))


def test_ordinary_glu_correctly_rejects_unnormalized_fp32():
    from flagmega.ir.ops.nn.matmul.packed_dense_matmul_glu import PackedDenseMatMulGlu
    raw, _, _, gate, up = _arguments()
    with pytest.raises(IRSchemaError, match='dtype/K'):
        PackedDenseMatMulGlu.prepare((raw, gate, up), {})
