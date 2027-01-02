# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""GEMV operands must be promoted before multiplying, including fused GLU."""
import importlib.util

import pytest

from flagmega.compiler.core.codegen.triton.templates import TritonTemplateRegistry


@pytest.mark.parametrize("family", ["dense_matmul", "dense_matmul_glu"])
@pytest.mark.gpu
def test_bf16_gemv_retains_product_bits_before_reduction(tmp_path, family):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    glu = family == "dense_matmul_glu"
    call = {
        "family": family, "variant": "split_n_gemv", "symbol": "run", "signature": "X, W, U, Y" if glu else "X, W, Y",
        "low_precision": True, "tile_n": 1, "block_k": 16, "n": 1, "k": 16,
        "source": "X", "source_offset": "_fm_k", "source_active": "_fm_k < 16",
        "weight": "W", "weight_offset": "_fm_n * 16 + _fm_k",
        "up_weight": "U", "up_offset": "_fm_n * 16 + _fm_k", "round_activation": False,
        "gate_clamp_max": None, "up_clamp": None, "eviction_policy": None,
        "result": "Y", "result_offset": "_fm_n", "result_active": "_fm_n < 1",
        "writer_active": "True", "output_type": "tl.float32",
    }
    body = TritonTemplateRegistry().render("kernels/matmul/dense_matmul/split_n_gemv.py.jinja", {
        "render_calls": [call], "split_n_family": family, "distributed_entry": False, "mesh_hierarchy": (1,),
    })
    path = tmp_path / "gemv_product_precision.py"
    path.write_text("import triton\nimport triton.language as tl\n" + body)
    spec = importlib.util.spec_from_file_location("gemv_product_precision", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Both operands are exactly representable BF16; their product requires
    # more mantissa bits. FP32 accumulation cannot recover a rounded product.
    x = torch.full((16, ), 1.0078125, device="cuda", dtype=torch.bfloat16)
    w = x.clone()
    y = torch.empty((1, ), device="cuda", dtype=torch.float32)
    if glu:
        gate = -w / 4
        module.run[(1, )](x, gate, w, y)
        expected = torch.nn.functional.silu((x.float() * gate.float()).sum()) * (x.float() * w.float()).sum()
    else:
        module.run[(1, )](x, w, y)
        expected = (x.float() * w.float()).sum()
    torch.testing.assert_close(y, expected.reshape(1), rtol=1e-6 if glu else 0, atol=0)
