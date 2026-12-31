# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.compiler.core.passes.distributed.policy import lower_vectorization_contracts


def test_cloned_result_boundary_retains_its_exact_packed_compute_operands():
    scalar = fm.tensor_type("bfloat16", (1, 16))
    vector = fm.tensor_type(fm.vector_type("bfloat16", (8, )), (1, 2))
    lhs = fm.Node("lhs", "builtin.var", (), scalar, attrs={"name": "lhs"})
    rhs = fm.Node("rhs", "builtin.var", (), scalar, attrs={"name": "rhs"})
    lhs_pack = fm.Node(
        "lhs.pack",
        "tensors.repack",
        (lhs.id, ),
        vector,
        attrs={"lanes": (8, ), "axis": 1},
        metadata={
            "vectorization_internal": True,
            "vectorization_role": "pack",
            "vectorization_root": "sum",
        },
    )
    rhs_pack = fm.Node(
        "rhs.pack",
        "tensors.repack",
        (rhs.id, ),
        vector,
        attrs={"lanes": (8, ), "axis": 1},
        metadata={
            "vectorization_internal": True,
            "vectorization_role": "pack",
            "vectorization_root": "sum",
        },
    )
    original = fm.Node(
        "sum.compute",
        "math.add",
        (lhs_pack.id, rhs_pack.id),
        vector,
        metadata={
            "vectorization_internal": True,
            "vectorization_role": "compute",
            "vectorization_root": "sum",
        },
    )
    cloned = fm.Node(
        "sum.compute.specialized",
        "math.add",
        (lhs_pack.id, rhs_pack.id),
        vector,
        metadata={
            "cloned_for_function_variant": "packed_boundary",
            "vectorization_candidate": "vectorization.add.last_axis",
            "vectorization_attrs": {},
            "vectorization_internal": True,
            "vectorization_role": "compute",
            "vectorization_root": "sum",
            "vector_axes": (1, ),
            "vector_lanes": (8, ),
            "vectorized_from": "math.add",
        },
    )
    boundary = fm.Node(
        "sum.specialized",
        "tensors.bitcast",
        (cloned.id, ),
        scalar,
        metadata={
            "cloned_for_function_variant": "packed_boundary",
            "vectorization_candidate": "vectorization.add.last_axis",
            "vectorization_attrs": {},
            "vector_axes": (1, ),
            "vector_lanes": (8, ),
            "vectorized_from": "math.add",
        },
    )
    module = fm.IRModule(
        "ftt",
        "norm_bindings_finalized",
        (lhs, rhs, lhs_pack, rhs_pack, original, cloned, boundary),
        (),
        "main",
    )

    lowered = lower_vectorization_contracts(module)

    assert lowered.node_map[cloned.id].op == "math.add"
    assert lowered.node_map[cloned.id].inputs == (lhs_pack.id, rhs_pack.id)
    assert lowered.node_map[cloned.id].type == vector
    assert lowered.node_map[boundary.id].op == "tensors.bitcast"
    assert lowered.node_map[boundary.id].inputs == (cloned.id, )
    assert lowered.node_map[boundary.id].type == scalar
    assert lhs_pack.id in lowered.node_map
    assert rhs_pack.id in lowered.node_map


@pytest.mark.parametrize("shape_ops_on_result", [False, True])
def test_specialized_clone_retains_pad_and_slice_in_its_vector_expression(shape_ops_on_result):
    input_type = fm.tensor_type("bfloat16", (1, 12))
    provenance = {
        "cloned_for_function_variant": "packed_boundary",
        "vectorization_candidate": "vectorization.add.last_axis",
        "vectorization_attrs": {},
        "vector_axes": (1,),
        "vector_lanes": (8,),
        "vectorized_from": "math.add",
    }
    internal = {"vectorization_internal": True, "vectorization_root": "original_add"}

    class Graph(fm.Module):
        def forward(self):
            value = self.input("value", input_type)
            padded = fm.F.tensors.pad(value, pad_end=(1, 4), name="pad", metadata=internal)
            sliced = fm.F.tensors.slice_to_shape(padded, shape=(1, 16), name="slice", metadata=internal)
            packed = fm.F.tensors.repack(sliced, lanes=(8,), axis=1, name="pack", metadata=internal)
            compute = fm.F.math.add(
                packed, packed, name="add.specialized",
                metadata={**internal, **provenance, "vectorization_role": "compute"},
            )
            if shape_ops_on_result:
                padded_result = fm.F.tensors.pad(
                    compute, pad_end=(0, 1), name="result.pad", metadata=internal,
                )
                sliced_result = fm.F.tensors.slice_to_shape(
                    padded_result, shape=(1, 2), name="result.slice", metadata=internal,
                )
                result = fm.F.tensors.bitcast(
                    sliced_result, "bfloat16", name="result.specialized", metadata=provenance,
                )
            else:
                result = fm.F.tensors.slice_to_shape(
                    compute, shape=(1, 1), name="result.specialized", metadata=provenance,
                )
            self.function("layer.specialized", (value,), (result,))
            entry = self.input("entry", input_type)
            call = self.call("builtin.call", (entry,), result.type, attrs={"callee": "layer.specialized"})
            self.function("main", (entry,), (call,))

    module = fm.verify_module(Graph(dialect="ftt", stage="norm_bindings_finalized", entry="main").build())
    lowered = fm.verify_module(lower_vectorization_contracts(module))

    assert lowered.node_map["pack"].inputs == ("slice",)
    assert lowered.node_map["slice"].inputs == ("pad",)
    assert lowered.node_map["add.specialized"].inputs == ("pack", "pack")
    assert lowered.node_map["add.specialized"].metadata["prepared_from_vectorization"] is True
    assert lowered.node_map["result.specialized"].metadata["vector_boundary"] == "specialized_semantic_to_logical"
