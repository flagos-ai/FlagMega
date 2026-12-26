# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed matmul."""

from __future__ import annotations

from itertools import product

from flagmega.errors import IRSchemaError
from flagmega.ir import IRType, NoneType
from flagmega.ir.ops.core import get_definition
from flagmega.ir.types.distributed_inference import broadcast_ir_type
from flagmega.passes.distributed.providers.core import memory_cost_factors
from flagmega.passes.distributed.providers.matmul_layouts import (
    _operand_layouts,
    _typed_inputs,
    align_rhs_reduction_policy,
)
from flagmega.passes.distributed.search.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProviderBase,
)

PackedMatMul = get_definition("ftt.packed_matmul")


class PackedMatMulCandidateProvider(DistributedCandidateProviderBase):
    """nncase PackedMatMulDistributedCandidates: align K, preserve M and N.

    The Python search keeps logical originators and creates requested layouts
    on edges. Include those target leaf requests here as well as the layouts
    propagated from producers; reshard planning proves each selected edge.
    """

    op_names = frozenset({PackedMatMul.op_name})
    allows_partial_inputs = False
    is_exhaustive = True

    def _enumerate_candidates(
        self, context: DistributedCandidateContext,
    ) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        if len(context.available_input_types) != len(PackedMatMul.input_parameters):
            return ()
        lhs_types = _operand_layouts(context, PackedMatMul.lhs.index)
        rhs_types = _operand_layouts(context, PackedMatMul.rhs.index)
        scales = tuple(dict.fromkeys(
            broadcast_ir_type(value, context.placement)
            for value in context.available_input_types[PackedMatMul.scale.index]
        ))
        has_addend = any(
            not isinstance(value, NoneType)
            for value in context.available_input_types[PackedMatMul.addend.index]
        )
        results: list[DistributedCandidate] = []
        seen: set[tuple[IRType, ...]] = set()
        for lhs, rhs, scale in product(lhs_types, rhs_types, scales):
            aligned_rhs = align_rhs_reduction_policy(lhs, rhs)
            if aligned_rhs is None:
                continue
            inputs = (lhs, aligned_rhs, scale, NoneType())
            try:
                output = PackedMatMul.infer_type(_typed_inputs(inputs), node.attrs)
                if has_addend:
                    inputs = (lhs, aligned_rhs, scale, output)
                    output = PackedMatMul.infer_type(_typed_inputs(inputs), node.attrs)
            except IRSchemaError:
                continue
            if inputs in seen:
                continue
            seen.add(inputs)
            factors = context.operation_cost_model.cost_factors(PackedMatMul, _typed_inputs(inputs), node.attrs, output)
            results.append(DistributedCandidate(
                f"distribution.{node.id}.packed_matmul",
                output, inputs,
                context.operation_cost_model.get_latency(
                    factors if factors is not None else memory_cost_factors(
                        output, inputs, dim_bindings=context.operation_cost_model.dim_bindings), output),
                "packed-matmul-operand-sbp",
                objective_kind="analytic" if factors is not None else "heuristic",
                objective_model=(
                    context.operation_cost_model.identity if factors is not None
                    else "flagmega.packed-matmul-output-bytes/v1"
                ),
                objective_evidence=(
                    "producer-candidate-layout", "packed-rhs-n-policy",
                    "lhs-aligned-reduction-policy",
                    "operation-owned-distributed-type-inference",
                    "op-definition-cost-factors",
                ),
            ))
        return tuple(results)
