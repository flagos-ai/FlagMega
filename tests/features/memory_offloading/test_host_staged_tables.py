# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rows regression coverage."""

import pytest


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("padding_idx", [None, 0])
def test_q8_host_embedding_lazy_batch_matches_tokenwise(tmp_path, dtype, padding_idx):
    import numpy as np

    torch = pytest.importorskip("torch")
    from flagmega.runtime.host_staged.decode_entry import ArtifactHostTokenEmbedding

    rng = np.random.default_rng(123)
    packed = rng.integers(0, 256, (16, 4, 34), dtype=np.uint8)
    scales = rng.uniform(-2, 2, (16, 4)).astype("<f2")
    scales[1, :] = [0.0, -0.0, np.nan, 1.0]
    packed[..., :2] = scales.view(np.uint8).reshape(16, 4, 2)
    path = tmp_path / "q8_embedding.bin"
    path.write_bytes(packed.tobytes())
    row_bytes = packed[0].nbytes
    descriptor = {
        "encoding": "q8_0",
        "host_dtype": dtype,
        "host_shape": [1, 128],
        "row_bytes": row_bytes,
        "offset": 0,
        "nbytes": packed.nbytes,
        "padding_idx": padding_idx,
    }
    embedding = ArtifactHostTokenEmbedding(path, descriptor, 16, pin_memory=True)
    try:
        tokens = torch.tensor([0, 1, 5, 1, 15, 0, 7])
        tdtype = getattr(torch, dtype)
        output = torch.empty((len(tokens), 128), dtype=tdtype)
        expected = torch.empty_like(output)
        embedding.gather_batch_into(tokens, (), output)
        for index, token in enumerate(tokens.tolist()):
            embedding.gather_into(token, (), memoryview(expected[index].view(torch.uint8).numpy()).cast("B"))
        assert torch.equal(output.view(torch.uint8), expected.view(torch.uint8))
        embedding._cache.clear()
        single = torch.empty_like(output[:1])
        for i in (0, 1, 3):
            embedding.gather_batch_into(tokens[i:i + 1], (), single)
            assert torch.equal(single.view(torch.uint8), expected[i:i + 1].view(torch.uint8))
        assert tuple(embedding._cache) == ((0, 1) if padding_idx is None else (1,))
    finally:
        embedding.close()

@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_iq4_nl_host_lookup_batched_decode_matches_reference(tmp_path, dtype, monkeypatch):
    import numpy as np

    torch = pytest.importorskip("torch")
    from flagmega.ir.formats.host_fp8 import dequantize_iq4_nl_rows
    from flagmega.ir.formats.quantized import decode_native_rows
    from flagmega.runtime.host_staged.decode_entry import ArtifactHostLookupTable, _HostRowFile

    rng = np.random.default_rng(77)
    num_rows, blocks_per_row = 12, 4
    packed = rng.integers(0, 256, (num_rows, blocks_per_row, 18), dtype=np.uint8)
    scales = rng.uniform(-2.0, 2.0, (num_rows, blocks_per_row)).astype("<f2")
    packed[..., :2] = scales.view(np.uint8).reshape(num_rows, blocks_per_row, 2)
    raw = packed.reshape(num_rows, -1)

    ref_f32 = decode_native_rows(torch.from_numpy(raw.copy()), "IQ4_NL")
    got_f32 = np.frombuffer(dequantize_iq4_nl_rows(raw.tobytes(), num_rows, "float32"), dtype="<f4").reshape(num_rows, -1)
    np.testing.assert_array_equal(got_f32, ref_f32.numpy())

    path = tmp_path / "iq4_nl.bin"
    path.write_bytes(raw.tobytes())
    row_bytes = raw.shape[1]
    width = blocks_per_row * 32
    descriptor = {
        "encoding": "gguf",
        "ggml_type": "IQ4_NL",
        "multipliers": [3, 5, 7],
        "sizes": [6, 6],
        "offsets": [0, 6],
        "host_dtype": dtype,
        "host_shape": [1, 2 * width],
        "row_bytes": row_bytes,
        "shards": [{"source": 0, "offset": 0, "nbytes": raw.nbytes, "row_end": num_rows}],
    }
    advised = []
    orig_advise = _HostRowFile.advise_willneed

    def spy_advise(self, offset, nbytes):
        advised.append((offset, nbytes))
        return orig_advise(self, offset, nbytes)

    monkeypatch.setattr(_HostRowFile, "advise_willneed", spy_advise)
    table = ArtifactHostLookupTable((path,), descriptor, eos=0, heads_per_ngram=1)
    try:
        gathered = table.gather(2, [1, 3]).clone()
        assert len(advised) >= 2
        # Second identical lookup should be served from cache without extra fadvise calls.
        before = len(advised)
        gathered_cached = table.gather(2, [1, 3]).clone()
        assert len(advised) == before
        assert torch.equal(gathered.view(torch.uint8), gathered_cached.view(torch.uint8))

        tokens = torch.tensor([2, 4, 2, 1], dtype=torch.int64)
        tdtype = getattr(torch, dtype)
        batch_out = torch.empty((len(tokens), 2 * width), dtype=tdtype)
        table.gather_batch_into(tokens, [1, 3], batch_out)
        ctx = [1, 3]
        for idx, tok in enumerate(tokens.tolist()):
            step_expected = table.gather(tok, ctx).reshape(-1)
            assert torch.equal(batch_out[idx].view(torch.uint8), step_expected.view(torch.uint8))
            ctx = [*ctx[1:], tok]
    finally:
        table.close()

@pytest.mark.parametrize("padding_idx", [None, 0])
def test_external_q8_host_embedding_batch_and_cache_match_tokenwise(tmp_path, padding_idx):
    import numpy as np

    torch = pytest.importorskip("torch")
    from flagmega.runtime.host_staged.decode_entry import ExternalHostTokenEmbedding

    rng = np.random.default_rng(99)
    packed = rng.integers(0, 256, (10, 4, 34), dtype=np.uint8)
    scales = rng.uniform(-1.5, 1.5, (10, 4)).astype("<f2")
    packed[..., :2] = scales.view(np.uint8).reshape(10, 4, 2)
    path = tmp_path / "ext_q8.bin"
    path.write_bytes(packed.tobytes())
    descriptor = {
        "encoding": "gguf",
        "ggml_type": "Q8_0",
        "host_dtype": "float32",
        "host_shape": [1, 128],
        "row_bytes": packed[0].nbytes,
        "offset": 0,
        "nbytes": packed.nbytes,
        "padding_idx": padding_idx,
    }
    embedding = ExternalHostTokenEmbedding(path, descriptor)
    try:
        tokens = torch.tensor([0, 3, 7, 3, 0, 9], dtype=torch.int64)
        batch_out = torch.empty((len(tokens), 128), dtype=torch.float32)
        embedding.gather_batch_into(tokens, (), batch_out)
        expected = torch.empty_like(batch_out)
        for idx, tok in enumerate(tokens.tolist()):
            embedding.gather_into(tok, (), memoryview(expected[idx].view(torch.uint8).numpy()).cast("B"))
        assert torch.equal(batch_out.view(torch.uint8), expected.view(torch.uint8))
    finally:
        embedding.close()
