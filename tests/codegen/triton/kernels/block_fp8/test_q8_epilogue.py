# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir
from flagmega.ir.core.model import Function
from flagmega.rules.neutral.helpers.utility import make_node


def _kernel(name, op, inputs, type_, params, attrs=None):
    return ir.Node(
        id=name, op="tir.kernel", inputs=inputs, type=type_,
        attrs={"semantic_op": op, "semantic_attrs": attrs or {}, "parameters": params},
    )


def test_verify_collapse_exports_one_packed_field_for_every_caller():
    from flagmega.codegen.triton.programs.verify_projections import fuse_verify_projections

    value_type = ir.tensor_type("float32", (8, 2048))
    gates_type = ir.tensor_type("float32", (8, 4))
    hc = _kernel("hc", "nn.hc8_pre_mix", (), ir.TupleType((value_type, gates_type)),
                 {"hc8_pre_mix_rows": 260})
    mixed, gates = tuple(make_node("builtin.get_item", name, (hc,), {"index": index}, {})
                         for index, name in enumerate(("mixed", "gates")))
    callees = tuple(ir.Node(id=name, op="tir.call", inputs=(), type=hc.type, attrs={"callee": "layer"})
                    for name in ("first", "next"))
    inputs = tuple(make_node("builtin.get_item", call.id + ".mixed", (call,), {"index": 0}, {}) for call in callees)
    projections = tuple(_kernel(f"p{index}", "math.block_scaled_matmul", (value.id,), value_type,
                                {"variant": "prefill_mma", "verify_m8": True})
                        for index, value in enumerate(inputs))
    layer = Function("layer", (), (mixed.id, gates.id))
    main = Function("main", (), tuple(node.id for node in projections))
    nodes, (layer, result_entry) = fuse_verify_projections(
        (hc, mixed, gates, *callees, *inputs, *projections), (layer, main), "main",
    )
    by_id = {node.id: node for node in nodes}
    assert result_entry == main
    assert layer.outputs == (mixed.id, gates.id, "hc.verify_q8")
    assert by_id[hc.id].attrs["parameters"]["verify_hc8_tile_n"] == 32
    assert by_id[hc.id].attrs["parameters"]["verify_q8_output"] == 2
    assert by_id[hc.id].attrs["parameters"]["verify_hc8_up_tc"] is True
    assert by_id[hc.id].attrs["parameters"]["verify_hc8_token_tile"] == 8
    assert by_id[hc.id].attrs["parameters"]["verify_hc8_packed_schedule"] is True
    for call, value, projection in zip(callees, inputs, projections, strict=True):
        packed = by_id[value.id + ".verify_q8"]
        assert packed.type == ir.tensor_type("uint8", (8, 2304))
        assert (packed.inputs, packed.attrs["index"]) == ((call.id,), 2)
        assert by_id[projection.id].inputs == (packed.id,)
        assert by_id[projection.id].attrs["parameters"]["verify_q8_input_k"] == 2048


def test_non_q8_hc8_uses_tensor_cores_only_for_verify():
    from flagmega.codegen.triton.programs.verify_projections import fuse_projections, fuse_verify_projections

    value_type = ir.tensor_type("float32", (8, 2048))
    hc = _kernel("hc", "nn.hc_pre_collapse", (), value_type, {"hc8_verify_m8": True})
    functions = (Function("main", (), (hc.id,)),)

    (verify,), _ = fuse_verify_projections((hc,), functions, "main")
    (prefill,), _ = fuse_projections((hc,), functions, "main", verify=False)

    assert verify.attrs["parameters"]["verify_hc8_up_tc"] is True
    assert verify.attrs["parameters"]["verify_hc8_tile_n"] == 32
    assert "verify_q8_output" not in verify.attrs["parameters"]
    assert "verify_hc8_up_tc" not in prefill.attrs["parameters"]
    assert prefill.attrs["parameters"]["verify_hc8_tile_n"] == 8
