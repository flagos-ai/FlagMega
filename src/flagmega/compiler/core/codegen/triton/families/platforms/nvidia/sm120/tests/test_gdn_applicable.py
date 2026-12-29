# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for SM120 GDN template applicability guards."""

from __future__ import annotations

from types import SimpleNamespace

from flagmega.compiler.core.codegen.triton.families.platforms.nvidia.sm120.gdn import (
    CONVOLUTION,
    RECURRENT,
    applicable,
)
from flagmega.ir import DistributedType, DType, Node, Placement, RefType, SBP, TupleType, tensor_type


def test_sm120_gdn_applicable_rejects_reusable_layer_arity_without_crashing() -> None:
    placement = Placement(hierarchy=(1,), name="x", hierarchy_levels="b")
    qkv_type = DistributedType(tensor_type(DType.BFLOAT16, (6, 10240)), (SBP.broadcast(), SBP.broadcast()), placement)
    state_type = RefType("gated_delta_net_state", ())
    weight_type = tensor_type(DType.BFLOAT16, (10240, 4))
    layer_id_type = tensor_type(DType.INT32, ())

    node_map = {
        "qkv": Node("qkv", "builtin.var", (), qkv_type),
        "state": Node("state", "builtin.var", (), state_type),
        "weight": Node("weight", "builtin.var", (), weight_type),
        "layer_id": Node("layer_id", "builtin.var", (), layer_id_type),
    }
    conv_node = Node(
        "conv",
        "nn.gdn_convolution",
        ("qkv", "state", "weight", "layer_id"),
        TupleType((qkv_type, state_type)),
        attrs={"conv_kernel_size": 4},
    )
    module = SimpleNamespace(metadata={}, node_map={**node_map, "conv": conv_node})
    context = SimpleNamespace(codegen_backend="triton", module=module)

    assert applicable(conv_node, context, CONVOLUTION) is False
    assert applicable(conv_node, context, RECURRENT) is False
