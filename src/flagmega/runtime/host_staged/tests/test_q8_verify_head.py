# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""GPU differential tests for the generalized Triton Q8-MMA verification head."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


@pytest.mark.gpu
def test_q8_verify_head_argmax_and_logits_match_reference():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    from flagmega.runtime.host_staged.verify_head import bind_q8_verify_head

    torch.manual_seed(101)
    vocab, hidden, rows = 4099, 256, 8
    codes_i8 = torch.randint(-127, 127, (vocab, hidden), dtype=torch.int8, device="cuda")
    codes_u8 = codes_i8.view(torch.uint8)
    scales = torch.rand((vocab, hidden // 32), dtype=torch.float16, device="cuda") * 0.02 + 0.001
    hidden_states = torch.randn((rows, hidden), dtype=torch.float32, device="cuda") * 0.3

    head, compute_logits = bind_q8_verify_head(codes_u8, scales, max_tokens=16)
    out_tok = torch.empty((rows,), dtype=torch.int32, device="cuda")
    head(hidden_states, None, out_tok)
    got_logits = compute_logits(hidden_states)
    out_buf = torch.empty((rows, vocab), dtype=torch.float32, device="cuda")
    assert compute_logits(hidden_states, out_buf) is out_buf

    w_ref = codes_i8.float() * scales.float().repeat_interleave(32, dim=1)
    ref_logits = hidden_states.bfloat16().float() @ w_ref.bfloat16().float().T
    torch.testing.assert_close(got_logits, ref_logits, rtol=1e-2, atol=5e-2)
    torch.testing.assert_close(out_buf, got_logits, rtol=0, atol=0)
    assert torch.equal(out_tok, got_logits.argmax(dim=-1).to(torch.int32))
