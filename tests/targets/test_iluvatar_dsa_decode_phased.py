# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU compile, safeguard, and phase-expansion tests for BI-V150 phased DSA decode."""

from __future__ import annotations

import ast
import re
from copy import deepcopy
from dataclasses import replace

import pytest

from flagmega import CompileOptions, Compiler, verify_module, write_artifact
from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.artifacts import verify_artifact
from flagmega.codegen.triton.renderer import render_triton_package
from flagmega.codegen.triton.selection import TritonTirSelectionPolicy
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.errors import CodegenError
from flagmega.ir import (
    DimVar,
    DType,
    ExecutionMesh,
    F,
    Module,
    Placement,
    VectorType,
    kernel_dispatch_of,
    tensor_type,
    verify_buffer_plan,
)
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.targets.iluvatar.bi_v150.target import IluvatarBiV150Target


def _build_dsa_module(
    *,
    g32_metadata: bool = True,
    layer_count: int = 40,
    num_calls: int = 1,
    num_query_heads: int = 16,
    num_kv_heads: int = 2,
    head_dim: int = 256,
    lanes: int = 8,
    topk_width: int = 2051,
    dynamic_tokens: bool = False,
    probability_rounding: str = "normalized",
    index_traversal: str = "slots",
    pooled_ratio: int | None = None,
):
    metadata = {}
    if g32_metadata:
        metadata["numerical_contract"] = "qwen4-gguf-w4a16-g32"
        metadata["imported_layer_indices"] = list(range(layer_count))
    seq_dim = DimVar("tokens", 2, 2048) if dynamic_tokens else 1
    q_type = tensor_type(VectorType(DType.BFLOAT16, (lanes,)), [seq_dim, num_query_heads, head_dim // lanes])
    topk_type = tensor_type(DType.INT32, [seq_dim, topk_width])
    state_cfg = PagedAttentionStateConfig(
        num_layers=max(layer_count, 1),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=256,
        num_blocks=16,
        lanes=lanes,
        cache_dtype=DType.BFLOAT16,
        pooled_ratio=pooled_ratio,
    )
    node_metadata = {}
    if dynamic_tokens:
        node_metadata = {
            "execution_mesh": ExecutionMesh.dynamic().to_data(),
            "kernel_program_kind": "ordinary",
        }

    class Graph(Module):
        def forward(self):
            q = self.input("q", q_type, id="q")
            topk = self.input("topk", topk_type, id="topk")
            state = self.input("state", state_cfg.ref_type, id="state")
            params = [q, topk, state]
            current = q
            for call_idx in range(num_calls):
                layer_id = self.input(
                    f"layer_id_{call_idx}",
                    tensor_type(DType.INT32, []),
                    id=f"layer_id_{call_idx}",
                )
                params.append(layer_id)
                current = F.nn.dsa_paged_attention(
                    current,
                    topk,
                    state,
                    layer_id,
                    scale=head_dim**-0.5,
                    layout=("seq", "head", "dim"),
                    hidden_size=num_query_heads * head_dim,
                    lanes=lanes,
                    probability_rounding=probability_rounding,
                    index_traversal=index_traversal,
                    name=f"dsa_{call_idx}",
                    metadata=node_metadata,
                )
            self.function("decode", params, (current,))

    return Graph(dialect="high_level", stage="imported", entry="decode", metadata=metadata).build()


def _compile_corex_single(module, *, stop_after: str | None = None):
    compiler = Compiler(
        CompileOptions(
            target="iluvatar-bi-v150",
            placement=Placement((1,), "x", "b"),
            codegen_backend="triton",
        )
    )
    return compiler.compile(module, stop_after=stop_after, expose_candidates=False)


def _valid_phased_raw_call():
    compiled = _compile_corex_single(_build_dsa_module())
    binding = describe_function_runtime_binding(compiled.module)
    raw = deepcopy(binding["call_abi"]["kernel_calls"][0])
    raw["platform"] = "iluvatar"
    return compiled.module, raw


def test_iluvatar_template_resolves_only_for_bi_v150():
    registry = TritonTemplateRegistry()
    resolved = registry.resolve(
        KernelTemplateSpec("dsa_paged_attention", "bi_v150_decode_phased", "iluvatar", "bi_v150")
    )
    assert resolved == (
        "kernels/attention/dsa_paged_attention/platforms/iluvatar/bi_v150/decode_phased.py.jinja"
    )
    for platform, arch in (("nvidia", "sm90"), ("nvidia", "sm120"), ("ascend", "c220")):
        with pytest.raises(CodegenError):
            registry.resolve(KernelTemplateSpec("dsa_paged_attention", "bi_v150_decode_phased", platform, arch))


def test_iluvatar_g32_dsa_decode_phased_compile_and_artifact_verify(tmp_path):
    compiled = _compile_corex_single(_build_dsa_module())
    verify_module(compiled.module, expected_stage="bufferized_tir", expected_dialect="bufferized_tir")
    tir_point = next(point for point in compiled.module.selection_points if point.id == "tir.dsa_0")
    assert tir_point.kind == "tir"
    assert compiled.module.selection_map["tir.dsa_0"].candidate_id == "tir.dsa_paged_attention.corex_decode_phased"
    dispatches = [
        dispatch
        for fn in (*compiled.module.prim_functions, *compiled.module.kernel_definitions)
        if (dispatch := kernel_dispatch_of(fn)) is not None and dispatch.semantic_op == "nn.dsa_paged_attention"
    ]
    assert len(dispatches) == 1
    assert dispatches[0].microkernel.parameters["d_chunk"] == 128
    ws_shapes = {
        ws.name: (ws.type.dtype, tuple(axis.fixed_value for axis in ws.type.shape))
        for ws in dispatches[0].workspaces
    }
    assert ws_shapes == {
        "scores": (DType.FLOAT32, (16, 2051)),
        "slot_base": (DType.INT64, (2051,)),
        "softmax_stats": (DType.FLOAT32, (16, 2)),
        "tile_acc": (DType.FLOAT32, (16, 33, 256)),
    }

    pkg_dir = tmp_path / "pkg"
    pkg = render_triton_package(compiled.module, pkg_dir)
    kernels = pkg["kernels"]
    assert len(kernels) == 3
    assert [launch["grid"] for launch in kernels] == [
        [16, 1, 1],
        [1056, 1, 1],
        [32, 1, 1],
    ]
    assert [launch["num_warps"] for launch in kernels] == [4, 4, 4]
    assert all(launch["requires_grid_wide_sync"] is False for launch in kernels)
    assert all(launch["program_kind"] == "ordinary" for launch in kernels)
    assert kernels[0]["entry_symbol"].endswith("_score")
    assert kernels[1]["entry_symbol"].endswith("_pv")
    assert all(not launch["entry_symbol"].endswith("_stats") for launch in kernels)
    assert kernels[0]["entry_symbol"].removesuffix("_score") == kernels[2]["entry_symbol"]

    source = (pkg_dir / "generated_kernels.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert "tle." not in source
    assert "distributed_barrier" not in source
    assert "tl.dot" not in source
    assert "tl.static_range" not in source

    builds = re.split(r"^def _flagmega_build_(\w+)\(\):\n", source, flags=re.M)
    bodies = dict(zip(builds[1::2], builds[2::2], strict=True))
    score_body = bodies[kernels[0]["entry_symbol"]]
    assert "head = tl.program_id(0)" in score_body
    assert "query_dim = tl.arange(0, 256)" in score_body
    assert "topk_offsets = tl.arange(0, 64)" in score_body
    assert "kv_head = head // 8" in score_body
    assert "kv_head_offset = kv_head.to(tl.int64) * 256" in score_body
    assert "for token_start in tl.range(0, 2051, 64):" in score_body
    assert "if head == 0:" in score_body
    assert "cache_base = slot_base + kv_head_offset" in score_body
    assert "score = tl.sum(key * query_value[None, :], axis=1) * " in score_body
    assert 'score = tl.where(valid_token, score, -float("inf"))' in score_body
    assert 'origin = tl.where(updated_max == -float("inf"), 0.0, updated_max)' in score_body
    assert "previous_scale = tl.where(running_sum > 0.0, tl.exp(running_max - origin), 0.0)" in score_body
    assert "probability = tl.where(valid_token, tl.exp(score - origin), 0.0)" in score_body
    assert "running_sum = running_sum * previous_scale + tl.sum(probability, axis=0)" in score_body
    assert "head_block" not in score_body
    assert "q_group" not in score_body
    assert "head_base" not in score_body
    assert score_body.count("tl.range(") == score_body.count("tl.range(0, 2051, 64)") == 1
    assert score_body.count("tl.store(") == 4
    pv_body = bodies[kernels[1]["entry_symbol"]]
    assert "d_block = pid % 2" in pv_body
    assert "head_tile = pid // 2" in pv_body
    assert "head = head_tile // 33" in pv_body
    assert "tile_idx = head_tile % 33" in pv_body
    assert "topk_offsets = tl.arange(0, 64)" in pv_body
    assert "kv_head = head // 8" in pv_body
    assert "cache_base = slot_base + kv_head * 256 + 131072" in pv_body
    assert "d = d_block * 128 + tl.arange(0, 128)" in pv_body
    assert "zeros = tl.zeros((128,), tl.float32)" in pv_body
    assert "d = d_block * 64" not in pv_body
    assert "zeros = tl.zeros((64,), tl.float32)" not in pv_body
    assert "head_block" not in pv_body
    assert "q_group" not in pv_body
    assert "head_base" not in pv_body
    assert "query_dim" not in pv_body
    assert "tl.range(" not in pv_body
    assert (
        pv_body.index("slot_base = tl.load(")
        < pv_body.index("running_max = tl.load(")
        < pv_body.index("running_sum = tl.load(")
        < pv_body.index("score = tl.load(")
        < pv_body.index("rounded_probability = probability.to(tl.bfloat16).to(tl.float32)")
        < pv_body.index("cache_base = slot_base + kv_head * 256 + 131072")
        < pv_body.index("d = d_block * 128 + tl.arange(0, 128)")
        < pv_body.index("value = tl.load(")
        < pv_body.index("tile_acc = tl.sum(rounded_probability[:, None] * value, axis=0)")
    )
    reduce_body = bodies[kernels[2]["entry_symbol"]]
    assert "head = pid // 2" in reduce_body
    assert "d_block = pid % 2" in reduce_body
    assert "d = d_block * 128 + tl.arange(0, 128)" in reduce_body
    assert "acc = tl.zeros((128,), tl.float32)" in reduce_body
    assert "tile_base = head * 8448 + d" in reduce_body
    assert "for t in tl.range(0, 33):" in reduce_body

    artifact_dir = tmp_path / "artifact"
    write_artifact(
        compiled.module,
        artifact_dir,
        target="iluvatar-bi-v150",
        emit_executable=True,
        codegen_backend="triton",
    )
    verify_artifact(artifact_dir)


def test_iluvatar_g32_dsa_decode_phased_reuses_workspace_across_layers(tmp_path):
    compiled = _compile_corex_single(_build_dsa_module(num_calls=2))
    pkg = render_triton_package(compiled.module, tmp_path / "pkg_two_layers")
    assert [launch["grid"] for launch in pkg["kernels"]] == [
        [16, 1, 1],
        [1056, 1, 1],
        [32, 1, 1],
        [16, 1, 1],
        [1056, 1, 1],
        [32, 1, 1],
    ]
    plan = verify_buffer_plan(compiled.module)
    workspace_bytes = plan.function_memory_space_bytes(compiled.module.entry, "workspace")
    assert 688472 <= workspace_bytes < 2 * 688472


def test_iluvatar_dsa_decode_phased_not_selected_for_other_workloads_and_targets():
    prefill_compiled = _compile_corex_single(_build_dsa_module(dynamic_tokens=True), stop_after="fuse-regions")
    assert prefill_compiled.module.selection_map["tir.dsa_0"].candidate_id == "tir.dsa_paged_attention.corex_prefill"

    multi_cta = Compiler(
        CompileOptions(
            target="iluvatar-bi-v150",
            placement=Placement((4, 4), "yx", "bb"),
            codegen_backend="triton",
        )
    ).compile(_build_dsa_module(), stop_after="schedule-kernels", expose_candidates=False)
    multi_dispatches = [
        dispatch
        for fn in (*multi_cta.module.prim_functions, *multi_cta.module.kernel_definitions)
        if (dispatch := kernel_dispatch_of(fn)) is not None and dispatch.semantic_op == "nn.dsa_paged_attention"
    ]
    assert len(multi_dispatches) == 1
    assert multi_dispatches[0].microkernel.implementation != "tir.dsa_paged_attention.corex_decode_phased"

    for non_g32 in (_build_dsa_module(g32_metadata=False), _build_dsa_module(g32_metadata=True, layer_count=28)):
        compiled = _compile_corex_single(non_g32, stop_after="schedule-kernels")
        dispatches = [
            dispatch
            for fn in (*compiled.module.prim_functions, *compiled.module.kernel_definitions)
            if (dispatch := kernel_dispatch_of(fn)) is not None and dispatch.semantic_op == "nn.dsa_paged_attention"
        ]
        assert len(dispatches) == 1
        assert dispatches[0].microkernel.implementation == "tir.dsa_paged_attention.decode"
        mk_point = next(
            point
            for point in compiled.module.selection_points
            if point.kind == "tir_microkernel"
        )
        assert all(
            candidate.id != "tir.dsa_paged_attention.corex_decode_phased"
            for candidate in mk_point.candidates
        )

    for target_name in ("nvidia-sm90", "nvidia-sm120"):
        compiled = Compiler(
            CompileOptions(target=target_name, codegen_backend="triton")
        ).compile(_build_dsa_module(), stop_after="schedule-kernels", expose_candidates=False)
        dispatches = [
            dispatch
            for fn in (*compiled.module.prim_functions, *compiled.module.kernel_definitions)
            if (dispatch := kernel_dispatch_of(fn)) is not None and dispatch.semantic_op == "nn.dsa_paged_attention"
        ]
        assert len(dispatches) == 1
        assert dispatches[0].microkernel.implementation != "tir.dsa_paged_attention.corex_decode_phased"


def test_iluvatar_dsa_decode_phased_falls_back_to_corex_decode_heads_when_absent():
    distributed = _compile_corex_single(_build_dsa_module(), stop_after="distribute").module
    base_target = IluvatarBiV150Target().with_placement(Placement((1,), "x", "b"))
    base_model = base_target.machine.triton_implementation_model()
    without_phased = replace(
        base_model,
        implementations=tuple(
            impl for impl in base_model.implementations if impl.id != "tir.dsa_paged_attention.corex_decode_phased"
        ),
    )
    fallback_target = IluvatarBiV150Target(triton_implementation_model=without_phased).with_placement(
        Placement((1,), "x", "b")
    )
    proposed = TritonTirSelectionPolicy(fallback_target.machine.annotate_workspaces).propose(
        distributed, fallback_target
    )
    point = next(item for item in proposed.selection_points if item.id == "tir.dsa_0")
    assert point.kind == "semantic_tir"
    assert point.default_candidate == "semantic.nn.dsa_paged_attention"
    assert point.candidates[0].parameters["corex_decode_heads"] is True
    assert point.candidates[0].parameters["task_mapping"] == TaskLaunchRecipe(16, 1, "ordinary").to_data()


def _ws_entry(raw, name):
    return next(item for item in raw["workspaces"] if item["formal"] == name)


def _input_entry(raw, name):
    return next(item for item in raw["inputs"] if item["formal"] == name)


def _output_entry(raw, name):
    return next(item for item in raw["outputs"] if item["formal"] == name)
