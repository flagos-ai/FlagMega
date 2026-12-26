# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton verify binding."""

from dataclasses import replace

from flagmega.ir import DistributedType, TensorType
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.ir.types.distributed_inference import all_broadcast


def _semantic(node):
    return node.attrs.get("semantic_op") if node.op == "tir.kernel" else None


def _parameters(node):
    return node.attrs.get("parameters", node.attrs.get("semantic_parameters", {}))


def _configure(node, **updates):
    key = "parameters" if "parameters" in node.attrs else "semantic_parameters"
    params = {**_parameters(node), **updates}
    if "distribution" in params:
        params["distribution"] = {**params["distribution"], "output_type": node.type}
    return replace(node, attrs={**node.attrs, key: params})


def _rows(value_type, *, verify=True):
    if isinstance(value_type, DistributedType) and (
        not all_broadcast(value_type) or value_type.partial is not None
        or any(size != 1 for size in value_type.placement.hierarchy)
    ):
        return None
    value = getattr(value_type, "tensor", value_type)
    if isinstance(value, TensorType) and value.rank == 2 and value.shape[1].is_fixed and (
        is_bounded_rows(value.shape[0], max_rows=MAX_SMALL_T) if verify else (
            value.shape[0].minimum is not None and value.shape[0].minimum >= 2 and value.shape[0].maximum > 8
        )
    ):
        return value


def _is_q6_verify(node):
    params = _parameters(node)
    return params.get("verify_m8") and params.get("variant") == "prefill_mma"
