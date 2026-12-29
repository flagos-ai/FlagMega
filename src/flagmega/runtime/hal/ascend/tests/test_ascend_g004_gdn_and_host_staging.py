# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import pytest


def table_fixture(directory):
    """Two shards with the decode model's 16 lookup heads and 136 bytes per row."""
    import torch

    directory.mkdir(parents=True, exist_ok=True)
    heads, size, columns = 16, 257, 34
    values = torch.randint(0, 256, (heads * size, columns),
                           dtype=torch.int32, generator=torch.Generator().manual_seed(7291))
    ends = (1799, heads * size)
    paths = tuple(directory / f"rows-{index}.bin" for index in range(len(ends)))
    header = b"table header" + bytes(20)
    for path, begin, end in zip(paths, (0, ends[0]), ends, strict=True):
        path.write_bytes(header + values[begin:end].numpy().tobytes())
    descriptor = dict(host_shape=[heads, columns], host_dtype="int32", row_bytes=columns * 4,
                      multipliers=[2**63 - 1, 3, 9], sizes=[size] * heads, offsets=list(range(0, heads * size, size)),
                      shards=[dict(source=i, offset=len(header), row_end=end) for i, end in enumerate(ends)])
    return paths, descriptor, values


def test_host_lookup_eager_shards_bit_exact(tmp_path):
    import torch
    from flagmega.runtime.host_staged.decode_entry import ArtifactHostLookupTable
    from flagmega.errors import RuntimeContractError

    paths, descriptor, values = table_fixture(tmp_path)
    table = ArtifactHostLookupTable(paths, descriptor, eos=0, heads_per_ngram=8)
    try:
        for path in paths:
            path.unlink()
        for token, context in [(0, [0, 1]), (2, [1, 0]), (256, [17, 11]), (1, [0, 0])]:
            expected = values[_rows(descriptor, token, context)]
            out = bytearray(expected.numel() * expected.element_size())
            table.gather_into(token, context, out)
            assert out == expected.numpy().tobytes()
            assert torch.equal(table.gather(token, context), expected)
    finally:
        table.close()
    # A source which disappears or cannot be opened still reports the normal
    # runtime contract error at gather time.
    missing = ArtifactHostLookupTable(paths, descriptor, eos=0, heads_per_ngram=8)
    try:
        with pytest.raises(RuntimeContractError, match="Cannot read host staging row"):
            missing.gather(2, [1, 0])
    finally:
        missing.close()


def _rows(descriptor, token, context):
    mixed = (token * descriptor["multipliers"][0]) & ((1 << 64) - 1)
    result = []
    previous_tokens = list(reversed(context))
    if 0 in previous_tokens:
        eos_index = previous_tokens.index(0)
        previous_tokens[eos_index:] = [0] * (len(previous_tokens) - eos_index)
    for order, previous in enumerate(previous_tokens, 1):
        mixed ^= (previous * descriptor["multipliers"][order]) & ((1 << 64) - 1)
        signed = mixed if mixed < 1 << 63 else mixed - (1 << 64)
        for head in range(8 * (order - 1), 8 * order):
            result.append(signed % descriptor["sizes"][head] + descriptor["offsets"][head])
    return result


def test_ascend_gdn_split_geometry():
    from flagmega.compiler.core.codegen.triton.implementation import ascend_gdn_v_split_geometry

    assert ascend_gdn_v_split_geometry(32, 128, 48) == (3, 40, 1, 64)
    assert ascend_gdn_v_split_geometry(24, 96, 48) == (2, 48, 0, 64)
    assert ascend_gdn_v_split_geometry(32, 128, 40) is None
    assert ascend_gdn_v_split_geometry(48, 128, 48) is None
