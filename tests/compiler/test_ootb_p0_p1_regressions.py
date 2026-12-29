# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for P0 OOTB correctness and P1 compiler scalability fixes."""

from __future__ import annotations

from argparse import Namespace

import pytest

from flagmega.abi.states.gdn import GatedDeltaNetState as AbiGdnState
from flagmega.compiler.core.codegen.triton.families.bindings.recurrent.gated_delta_net import gated_delta_net_call
from flagmega.errors import IRVerificationError
from flagmega.ir import F, Module, tensor_type, verify_module
from flagmega.ir.bufferization import (
    AllocationPolicy,
    AllocationStrategy,
    BufferPlan,
    MemoryAllocationScope,
    MemorySharingScope,
    MemorySpace,
    PhysicalBuffer,
)
from flagmega.ir.bufferization.verify import _verify_nonoverlap
from flagmega.compiler.core.rewrite.pattern_match.matcher import _cached_user_counts, _user_counts
from flagmega.compiler.core.rewrite.engine.core import RewriteEffectPolicy, RewriteResult, RewriteRule
from flagmega.compiler.core.rewrite.engine.rewriter import DataflowRewriter
from flagmega.runtime.states import GatedDeltaNetState as RuntimeGdnState


def test_gdn_state_unified_between_abi_and_runtime():
    assert AbiGdnState is RuntimeGdnState
    bare = RuntimeGdnState(convolution="conv", recurrent="rec")
    assert bare.config is None
    assert bare.tensor_fields() == {"convolution": "conv", "recurrent": "rec"}


def test_bucket_decode_defaults_max_num_seqs_to_one(monkeypatch):
    from flagmega.hosting.commands import compile as compile_cmd

    captured = {}

    def fake_import(model, **kwargs):
        captured.update(kwargs)
        return "ok"

    monkeypatch.setattr(compile_cmd, "import_model", fake_import)
    args = Namespace(
        model="m.gguf", revision=None, numerical_profile=None, max_num_seqs=None,
        max_batched_tokens=None, no_shape_bucket=False, entry=None, buckets=None,
        bucket="decode", fixed_tokens=None, context_tokens=None, qsa_query_block=None,
        in_place_gguf=False, full_model=True, target="nvidia-sm120",
    )
    assert compile_cmd._import_from_args(args) == "ok"
    assert captured["max_num_seqs"] == 1

    captured.clear()
    args.max_num_seqs = 8
    compile_cmd._import_from_args(args)
    assert captured["max_num_seqs"] == 8


def test_gdn_local_renderer_tiles_large_dv_for_zero_spill():
    def buf(name, shape, dtype="float32"):
        strides = []
        acc = 1
        for dim in reversed(shape):
            strides.append(acc)
            acc *= dim
        return {
            "buffer": name,
            "runtime_argument": name,
            "abi": {
                "local_capacity_shape": list(shape),
                "scalar_storage_strides": list(reversed(strides)),
                "scalar_dtype": dtype,
                "active_shape_expressions": [str(dim) for dim in shape],
                "runtime_byte_offset": 0,
            },
        }

    raw = {
        "semantic_attrs": {
            "num_key_heads": 16, "num_value_heads": 48,
            "key_head_dim": 128, "value_head_dim": 128,
            "qk_norm_mode": "add", "round_normalized_qk": False,
            "round_beta": False, "round_core": False,
            "epsilon": 1e-6, "qk_norm_epsilon": 1e-6,
        },
        "inputs": [
            {"formal": "qkv", "buffers": [buf("qkv", (1, 10240), "bfloat16")]},
            {"formal": "z", "buffers": [buf("z", (1, 6144), "bfloat16")]},
            {"formal": "b_weight", "buffers": [buf("b", (1, 48), "bfloat16")]},
            {"formal": "a_weight", "buffers": [buf("a", (1, 48), "bfloat16")]},
            {"formal": "a_log", "buffers": [buf("alog", (48,), "float32")]},
            {"formal": "dt_bias", "buffers": [buf("dt", (48,), "float32")]},
            {"formal": "norm_weight", "buffers": [buf("nw", (128,), "float32")]},
            {"formal": "state", "type": None, "buffers": [buf("conv", (1, 10240, 3), "bfloat16"), buf("rec", (1, 48, 128, 128), "float32")]},
        ],
        "outputs": [
            {"formal": "result_0", "buffers": [buf("out", (1, 6144), "bfloat16")]},
        ],
    }
    call = gated_delta_net_call(raw)
    assert call["tile_v"] == 32
    assert call["v_chunks"] == 4
    assert call["in_place_state"] is True

    raw["semantic_attrs"]["value_head_dim"] = 32
    small = gated_delta_net_call(raw)
    assert small["tile_v"] == 32
    assert small["v_chunks"] == 1


def test_dataflow_rewriter_region_incremental_verify_and_user_counts():
    class Chain(Module):
        def forward(self):
            x = self.input("x", tensor_type("float32", (4, 8)))
            y = self.input("y", tensor_type("float32", (4, 8)))
            mid = F.math.add(x, y, name="mid")
            out = F.math.add(mid, y, name="out")
            self.function("main", (x, y), (out,))

    mod = verify_module(Chain(dialect="high_level", stage="imported", entry="main", metadata={}).build())
    # Populate _USER_COUNTS cache before region rewrite
    assert _cached_user_counts(mod) == _user_counts(mod)

    from dataclasses import replace

    from flagmega.compiler.core.rewrite.pattern_match import OpPattern

    def fold_second_add(match, module):
        node = match.root
        if node.id != "out":
            return None
        mid_id = node.inputs[0]
        mid = module.node_map[mid_id]
        if mid.op != "math.add":
            return None
        return RewriteResult(
            replacement=replace(node, inputs=(mid.inputs[0], node.inputs[1])),
            removed_ids=(mid_id,),
        )

    rule = RewriteRule(
        "fold_second_add",
        OpPattern("math.add"),
        fold_second_add,
        effect_policy=RewriteEffectPolicy.PRESERVE,
    )
    rewritten = DataflowRewriter((rule,), remove_unused=False, rewrite_constants=False).rewrite(mod)
    assert "mid" not in rewritten.node_map
    assert _cached_user_counts(rewritten) == _user_counts(rewritten)
    assert rewritten.selection_map == {}


def test_verify_nonoverlap_sweep_line_catches_overlap():
    space = MemorySpace(
        "workspace", "device", 256, 1 << 30,
        AllocationStrategy.REUSE, AllocationPolicy.GRANULARITY_ALIGNED,
        MemoryAllocationScope.FUNCTION, MemorySharingScope.BLOCK,
    )
    ok_plan = BufferPlan(
        alignment=256,
        workspace_bytes=1024,
        rdata_bytes=0,
        entry_inputs=(),
        entry_outputs=(),
        memory_spaces=(space,),
        physical_buffers=(
            PhysicalBuffer(id="b0", memory_space="workspace", size=512, alignment=256, start=0, function="main", live_start=0, live_end=5),
            PhysicalBuffer(id="b1", memory_space="workspace", size=512, alignment=256, start=0, function="main", live_start=6, live_end=10),
            PhysicalBuffer(id="b2", memory_space="workspace", size=512, alignment=256, start=512, function="main", live_start=2, live_end=8),
        ),
        buffers=(),
        functions=(),
    )
    _verify_nonoverlap(ok_plan)

    bad_plan = BufferPlan(
        alignment=256,
        workspace_bytes=1024,
        rdata_bytes=0,
        entry_inputs=(),
        entry_outputs=(),
        memory_spaces=(space,),
        physical_buffers=(
            PhysicalBuffer(id="b0", memory_space="workspace", size=512, alignment=256, start=0, function="main", live_start=0, live_end=5),
            PhysicalBuffer(id="b1", memory_space="workspace", size=512, alignment=256, start=256, function="main", live_start=3, live_end=8),
        ),
        buffers=(),
        functions=(),
    )
    with pytest.raises(IRVerificationError, match="overlap while live"):
        _verify_nonoverlap(bad_plan)
