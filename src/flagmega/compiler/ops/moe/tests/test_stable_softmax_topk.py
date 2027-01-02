# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check stable softmax routing under SM90 and its portable fallback."""

import pytest

from flagmega.compiler import CompileOptions, Compiler
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.ir import F, Module, tensor_type
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


def _compiled(experts, topk, normalize, *, bias):
    class Router(Module):
        def forward(self):
            logits = self.input("logits", tensor_type("float32", (5, experts)))
            args = (logits, self.input("bias", logits.type)) if bias else (logits,)
            routed = F.nn.moe_route(*args, topk=topk, normalize=normalize, weight_scale=0.75)
            indices, weights = F.tensors.get_items(routed, 0, 1)
            result = F.tensors.concat(F.tensors.cast(indices, "float32"), weights, axis=1)
            self.function("main", args, (result,))

    module = Router(dialect="high_level", stage="imported", entry="main").build()
    module = with_execution_mesh(module, ExecutionMesh.fixed(1))
    return Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="triton")).compile(module).module


@pytest.mark.parametrize("bias", [False, True])
def test_sm90_selects_stable_topk_for_unbiased_softmax(tmp_path, bias):
    module = _compiled(256, 8, True, bias=bias)
    route = next(s.candidate_id for s in module.selections if s.candidate_id.startswith("tir.moe_route."))
    assert route == ("tir.moe_route.portable" if bias else "tir.moe_route.stable_softmax_topk")
    if not bias:
        package = render_triton_package(module, tmp_path)
        kernel = next(kernel for kernel in package["kernels"] if kernel["calls"] == ["n1"])
        assert kernel["num_warps"] == 1


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize(("experts", "topk", "normalize"), [(256, 8, True), (250, 7, False)])
def test_sm90_stable_topk_matches_portable(tmp_path, experts, topk, normalize):
    from flagmega.artifacts import verify_artifact, write_artifact
    from flagmega.runtime import load
    from tests.devices import is_nvidia_sm90

    torch = pytest.importorskip("torch")
    if not is_nvidia_sm90():
        pytest.skip("SM90 CUDA is required")
    logits = torch.zeros((5, experts), dtype=torch.float32, device="cuda")
    logits[1] = torch.arange(experts, dtype=torch.float32, device="cuda") % 13
    logits[2, 0] = 1024.0
    logits[3].fill_(-float("inf"))
    logits[4, 1] = float("nan")
    actual = []
    for bias in (False, True):
        artifact = write_artifact(
            _compiled(experts, topk, normalize, bias=bias),
            tmp_path / str(bias), target="nvidia-sm90", emit_executable=True,
        )
        verify_artifact(artifact)
        inputs = (logits, torch.zeros_like(logits)) if bias else (logits,)
        output = torch.empty((5, 2 * topk), dtype=torch.float32, device="cuda")
        with load(artifact, device="cuda:0", trust_verified=True) as runtime:
            runtime.prepare(*inputs, output=output)
            runtime.run_into(output, *inputs)
            torch.cuda.synchronize()
        actual.append(output)

    torch.testing.assert_close(actual[0][:, :topk], actual[1][:, :topk], rtol=0, atol=0)
    torch.testing.assert_close(actual[0][:, topk:], actual[1][:, topk:], rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        actual[0][0, :topk], torch.arange(topk, dtype=torch.float32, device="cuda"), rtol=0, atol=0,
    )
