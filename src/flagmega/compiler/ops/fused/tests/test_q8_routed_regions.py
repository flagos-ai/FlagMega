# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed fallback and Hopper selection for GGUF activation-quantized expert routes."""

import pytest

from flagmega import CompileOptions, Compiler
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.compiler.core.importer.blocks.ffn import top_k_routes
from flagmega.compiler.models.qwen4_moe.experts import q8_routed_moe
from flagmega.compiler.ops.fused import form_structured_fused_regions
from flagmega.compiler.ops.fused.routed.fuse_q8 import DOWN_KIND, GATE_KIND, preserve_q8_routed_regions
from flagmega.ir import IRBuilder, TensorLayout, tensor_type
from flagmega.ir.formats.block_scaled import block_scaled_linear
from flagmega.ir.formats.quantized import BLOCK_BYTES
from flagmega.ir.functional import construction_scope

_WIDTH = 512
_EXPERTS = 9


def _graph(down_encoding, routes=8, *, gate_mode=None, source_layout=None):
    builder = IRBuilder(dialect="high_level", stage="imported")
    value = builder.var("value", tensor_type("float32", (1, _WIDTH), layout=source_layout or TensorLayout()))
    logits = builder.var("logits", tensor_type("float32", (1, _EXPERTS)))
    banks = []
    for name, encoding in (("gate", "IQ4_XS"), ("up", "IQ4_XS"), ("down", down_encoding)):
        meta = {"gguf_encoding": encoding}
        if name == "gate" and gate_mode is not None:
            meta["gguf_activation_quantization"] = gate_mode
        shape = (_EXPERTS, _WIDTH, (_WIDTH // 256) * BLOCK_BYTES[encoding])
        banks.append(builder.var(name, tensor_type("uint8", shape), metadata=meta))
    with construction_scope(builder):
        scores, ids = top_k_routes(logits, routes)
        result = q8_routed_moe(value, ids, scores, *banks)
    builder.function("main", (value, logits, *banks), (result,))
    return builder.build(entry="main")


def _bank(torch, generator, encoding):
    blocks = (_EXPERTS, _WIDTH, _WIDTH // 256)
    data = torch.randint(0, 256, (*blocks, BLOCK_BYTES[encoding]), dtype=torch.uint8, generator=generator)
    scale = (torch.rand(blocks, generator=generator) * 2**-15 + 2**-17).half()
    data[..., :2] = scale.view(torch.uint8).reshape(*blocks, 2)
    if encoding == "Q5_K":
        data[..., 2:4] = (0.75 * scale).view(torch.uint8).reshape(*blocks, 2)
    return data.flatten(-2)


def _reference(torch, arguments, down_encoding, routes):
    value, logits, gate, up, down = (arguments[name] for name in ("value", "logits", "gate", "up", "down"))
    selected, ids = torch.softmax(logits, dim=-1).topk(routes)
    scores = selected[0] / selected[0].sum()
    scale = torch.ones((_WIDTH, _WIDTH // 256))

    def project(x, bank, encoding):
        mode = "ggml_q8_1_ds4" if encoding == "Q5_K" else "ggml_q8_1_fp32"
        return block_scaled_linear(
            x, bank, scale, block_n=1, block_k=256, weight_encoding=encoding, activation_quantization=mode,
        )

    terms = []
    for expert, score in zip(ids[0].tolist(), scores, strict=True):
        activated = torch.nn.functional.silu(project(value, gate[expert], "IQ4_XS"))
        hidden = activated * project(value, up[expert], "IQ4_XS")
        terms.append(project(hidden, down[expert], down_encoding) * score)
    result, *rest = terms
    for term in rest:
        result = result + term
    return result


@pytest.mark.parametrize(("encoding", "routes"), [("IQ4_XS", 8), ("Q5_K", 8), ("Q5_K", 4)])
def test_q8_routes_preserve_projection_math_and_score_order(encoding, routes):
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(1761)
    arguments = {
        "value": torch.randn((1, _WIDTH), generator=generator), "logits": torch.arange(_EXPERTS).reshape(1, -1).float(),
        "gate": _bank(torch, generator, "IQ4_XS"), "up": _bank(torch, generator, "IQ4_XS"),
        "down": _bank(torch, generator, encoding),
    }
    source = _graph(encoding, routes)
    region_graph = form_structured_fused_regions(preserve_q8_routed_regions(source))
    kinds = {node.attrs["schedule_hint"]["fusion_kind"] for node in region_graph.nodes if node.op == "builtin.fused_region"}
    assert kinds & {GATE_KIND, DOWN_KIND} == ({GATE_KIND, DOWN_KIND} if routes == 8 else set())
    expected = _reference(torch, arguments, encoding, routes)
    for graph in (source, region_graph):
        (actual,) = TorchEvaluator(DictWeightResolver({})).run(graph, arguments)
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=2e-6)


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q5_K"])
def test_hopper_selects_only_matching_native_activation_contracts(encoding):
    compiler = Compiler(CompileOptions(target="nvidia-sm90"))
    module = compiler.compile(_graph(encoding), stop_after="fuse-regions").module
    scheduled = {cand.id for point in module.selection_points for cand in point.candidates}
    assert {f"tir.{kind}.sm90_packed_q8" for kind in (GATE_KIND, DOWN_KIND)} <= scheduled
    source = _graph(encoding, gate_mode="none")
    module = compiler.compile(source, stop_after="fuse-regions").module
    scheduled = {cand.id for point in module.selection_points for cand in point.candidates}
    assert f"tir.{GATE_KIND}.sm90_packed_q8" not in scheduled


def test_routed_gate_does_not_claim_a_strided_activation():
    module = _graph("Q5_K", source_layout=TensorLayout(strides=(2 * _WIDTH, 2)))
    fused = form_structured_fused_regions(preserve_q8_routed_regions(module))
    kinds = {node.attrs["schedule_hint"]["fusion_kind"] for node in fused.nodes if node.op == "builtin.fused_region"}
    assert GATE_KIND not in kinds
