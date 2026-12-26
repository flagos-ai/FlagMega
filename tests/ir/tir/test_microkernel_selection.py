# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from flagmega import ir as fm
from flagmega.abi.programs.kernel_dispatch import selected_kernel_node
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir.tir.serde_verify.serialization import tir_from_data, tir_to_data


def _microkernel(implementation: str = "triton.packed_qkv.blocked") -> fm.TIRMicroKernelSelection:
    return fm.T.microkernel_selection(
        implementation=implementation,
        family="packed_qkv_parallel_linear",
        variant="blocked",
        parameters={"block_m": 16, "block_n": 128},
        facts={"estimated_cycles": 42},
        requires=("tensor_core", ),
    )


def test_legacy_dispatch_constructor_rejects_target_fields():
    with pytest.raises(TypeError, match="candidate"):
        fm.T.kernel_dispatch(
            semantic_op="ftt.matmul",
            candidate="triton.matmul.blocked",
            arguments=("lhs", "rhs"),
            outputs=("output",),
            parameters={"family": "matmul", "variant": "blocked", "block_m": 16},
            facts={"requires": "tensor_core", "estimated_cycles": 7},
        )
