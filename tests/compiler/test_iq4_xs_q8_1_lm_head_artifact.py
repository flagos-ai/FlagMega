# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import lm_head
from tests.compiler.test_iq4_xs_q8_1_lm_head import _cli, _graph, sm120 as sm120


@pytest.mark.gpu
@pytest.mark.parametrize("rows", (1, 6))
def test_cli_synthetic_lm_head_artifact(tmp_path, monkeypatch, sm120, rows):
    import triton
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1 import lm_head as kernels
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.glu_wpr import q8_prepare_w8

    torch = sm120
    n, k = 131072, 5120
    source = ir.emit_module(_graph(rows, n), tmp_path / "imported.py")
    artifact = tmp_path / "artifact"
    _cli("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    _cli("compile", "--input", source, "--target", "nvidia-sm120", "--codegen-backend", "triton",
         "--placement", "x=1/b", "--emit-executable", "--output", artifact)
    _cli("artifact", "verify", artifact)

    rng = torch.Generator(device="cuda").manual_seed(7)
    x = torch.rand((rows, k), generator=rng, device="cuda", dtype=torch.bfloat16) - 0.5
    w = torch.randint(256, (n, k // 256, 136), generator=rng, device="cuda", dtype=torch.uint8)
    w[..., 0], w[..., 1] = 0, 0x14  # Fixed finite FP16 multiplier in each super-block.
    w = w.flatten(1)
    scale = torch.zeros((n, k // 256), dtype=torch.float32)
    inputs = []
    result_buffers = (torch.empty((rows, n)), torch.empty(rows, dtype=torch.int32))
    for i, tensor in enumerate((x, w, scale, *result_buffers)):
        path = tmp_path / f"input{i}.pt"
        torch.save(tensor.cpu(), path)
        inputs.extend(("--input", path))

    q8 = torch.empty((rows, k // 32, 36), device="cuda", dtype=torch.uint8)
    q8_prepare_w8[(triton.cdiv(rows * (k // 32), 8),)](x, q8, k, ROWS=rows, num_warps=8)
    expected = torch.empty((rows, n), device="cuda")
    if rows == 1:
        kernels.iq4_q8_lm_head_warp_row[(triton.cdiv(n, 4),)](
            q8, w, w, expected, expected, n, k, 0, ROWS_PER_WARP=1,
            **lm_head.compile_options(4, 64),
        )
    else:
        baseline = lm_head.MultirowConfig(warps=4, rows_per_warp=2, registers=128)
        kernels.iq4_q8_lm_head_warp_row_m[(triton.cdiv(n, baseline.tile),)](
            q8, w, w, expected, expected, n, k, 0, ROWS=rows,
            **baseline.constexprs(), **baseline.options(),
        )

    output, ttgir = tmp_path / "output.pt", tmp_path / "ttgir"
    bad = tmp_path / "short_token.pt"
    torch.save(torch.empty(rows - 1, dtype=torch.int32), bad)
    error = _cli("artifact", "run", artifact, *inputs[:-1], bad, "--device", "cuda:0",
                 "--output", output, expect_exit=60)
    assert "next_token" in error["error"]["message"]
    assert "invalid dtype or extent" in error["error"]["message"]

    with monkeypatch.context() as patch:
        patch.setenv("TRITON_ALWAYS_COMPILE", "1")
        run = _cli("artifact", "run", artifact, *inputs, "--device", "cuda:0", "--output", output,
                   "--dump-ttgir", ttgir)
    logits, token = torch.load(output, map_location="cpu", weights_only=True)
    reference = expected.cpu()
    assert torch.isfinite(logits).all() and logits.norm() > 0
    torch.testing.assert_close(logits, reference, rtol=0, atol=0)
    torch.testing.assert_close(token, reference.argmax(dim=1).int(), rtol=0, atol=0)
    dumps = list((ttgir / "raw").rglob("*.ttgir"))
    assert len(dumps) == len(run["resources"]) == 4
    assert all("ttg.convert_layout" not in path.read_text() for path in dumps)
    assert all(resource["spill_bytes"] == 0 for resource in run["resources"])
