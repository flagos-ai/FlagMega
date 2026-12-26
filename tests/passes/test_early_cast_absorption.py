# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Early numeric boundaries retain BF16 rounding and shape-only references."""
import pytest
import torch
from dataclasses import replace

from flagmega import ir as fm
from flagmega.evaluator import DictWeightResolver, TorchEvaluator, PagedAttentionStateConfig, create_paged_attention_state
from flagmega.passes.functions.propagate_post_boundary_pack import post_function_boundary_pack_propagation
from flagmega.targets import NvidiaSm90Target
from flagmega.ir.ops.core import get_definition
from flagmega.ir.core.memory_effect import MemoryEffect


def test_no_fusion_relations_delegate_to_original_protocols():
    definition = get_definition("math.add")
    mesh = fm.Placement((2, 2), "yx", "bb")
    kind = fm.DistributedType(fm.tensor_type("float32", (4, )), (fm.SBP.broadcast(), ), mesh)
    choices, attrs = ((kind, ), (kind, )), {}
    for name, args in (("distributed_input_type_tuples", (choices, attrs)), ("distributed_output_type_candidates",
                                                                             (choices, kind, attrs)),
                       ("infer_distributed_input_types", (kind, (kind.tensor, kind.tensor), attrs))):
        method = getattr(definition, name)
        old = method.__func__.__wrapped__(definition, *args)
        new = method(*args)
        assert tuple(new) == tuple(old)


def test_postops_output_and_inverse_use_preconversion_result_type():
    from flagmega.ir.fusion.op_fusion import _inverse_post_types
    raw = fm.tensor_type("bfloat16", (4, ))

    @fm.fusion(raw)
    def widen(x):
        return fm.F.tensors.cast(x, "float32", rounding_contract="preserve")

    mesh = fm.Placement((2, 2), "yx", "bb")
    value = fm.DistributedType(raw, (fm.SBP.split_contiguous((0, ), 1), ), mesh)
    attrs = {"post_ops": (widen, )}
    definition = get_definition("math.add")
    output, = definition.distributed_output_type_candidates(((value, ), (value, )), widen.output_type, attrs)
    assert definition.infer_distributed_input_types(output, (raw, raw), attrs) == ((value, value), )
    tuple_result = fm.TupleType((output, value))
    assert _inverse_post_types(tuple_result, {"post_ops": (widen, None)}) == (fm.TupleType((value, value)), )


def test_unknown_fusion_inverse_stays_undeclared():
    raw = fm.tensor_type("float32", (4, ))

    @fm.fusion(raw)
    def shared_expression(x):
        return fm.F.math.mul(x, x)

    mesh = fm.Placement((2, 2), "yx", "bb")
    value = fm.DistributedType(raw, (fm.SBP.broadcast(), ), mesh)
    definition = get_definition("math.add")
    assert definition.infer_distributed_input_types(value, (raw, raw), {"pre_ops": {"lhs": shared_expression}}) is None
