# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ordinary launches and numerical eligibility under the built-in policy."""

from dataclasses import replace

import pytest

from flagmega import ir
from flagmega.codegen.triton import render_triton_package
from flagmega.compiler import Compiler
from flagmega.selection import apply_plan, override_plan
from flagmega.options import CompileOptions
from tests.codegen.triton.kernels.block_fp8.test_hc_epilogue_fusion import _hc_graph
from tests.codegen.triton.kernels.block_fp8.test_iq4_xs_dp4a import _projection as gated_projection
from tests.codegen.triton.kernels.block_fp8.test_q6_k_dp4a_q8 import projection
from tests.compiler.test_routed_bank_down import _module as routed_down
from tests.passes.test_execution_domain_generalization import _projection as row_projection


def _with_argmax(module):
    result = module.node_map["projection"]
    definition = ir.get_definition("nn.greedy_sample")
    sample = definition.prepare((result,), {})
    token = ir.Node("next_token", "nn.greedy_sample", (result.id,),
                    sample.result_type, sample.effect, sample.attrs)
    function = replace(module.functions[0], outputs=(result.id, token.id))
    return replace(module, nodes=(*module.nodes, token), functions=(function,))


@pytest.mark.parametrize("encoding,safe,explicit", [
    ("Q5_K", "dp4a_q5_k_v4", "dp4a_q5_k"),
    ("IQ4_XS", "simt_iq4_xs_v4", "dp4a_iq4_xs_v4.tile-n-4.warps-16.pre-load.cache-cs"),
])
def test_routed_bank_down_numerical_safety_guard(encoding, safe, explicit):
    compiler = Compiler()
    proposed = compiler.compile(routed_down(encoding, False), stop_after="fuse-regions").module
    point = next(point for point in proposed.selection_points if point.id == "tir.acc7")
    assert point.default_candidate.startswith(f"tir.routed_bank_down.{safe}.")
    alternative = f"tir.routed_bank_down.{explicit}"
    assert alternative in {candidate.id for candidate in point.candidates}
    edited = apply_plan(proposed, override_plan(proposed, ((point.id, alternative),)))
    lowered = compiler.compile(edited, stop_after="lower-tir").module
    dispatch = ir.kernel_dispatch_for_call(lowered, lowered.node_map["acc7"])
    assert dispatch.microkernel.implementation == alternative


def test_launch_geometry_default_is_applied_during_lowering():
    result = Compiler().compile(projection(k=2048, n=248320), stop_after="lower-tir").module
    point = next(point for point in result.selection_points if point.id == "launch.projection")
    assert point.default_candidate != "default"
    assert result.selection_map[point.id].candidate_id == point.default_candidate
    assert result.node_map["projection"].metadata["kernel_num_warps"] == 2
    assert result.node_map["projection"].metadata["kernel_maxnreg"] == 64


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q5_K", "Q6_K"])
def test_scalar_projection_fallback_remains_an_explicit_override(tmp_path, encoding):
    compiler = Compiler()
    source = (projection(k=512, n=32) if encoding == "Q6_K" else
              row_projection(32, 512, encoding=encoding, metadata={"execution_mesh": (1,)}))
    proposed = compiler.compile(source,
                                stop_after="fuse-regions").module
    edited = apply_plan(proposed, override_plan(proposed, (("tir.projection", "tir.block_fp8.simt"),)))
    final = compiler.compile(edited).module
    assert final.selection_map["tir.projection"].candidate_id == "tir.block_fp8.simt"
    kernel, = render_triton_package(final, tmp_path)["kernels"]
    assert kernel["grid"] == ([4, 1, 1] if encoding == "Q6_K" else [1, 1, 1])
    assert not kernel["requires_grid_wide_sync"]
