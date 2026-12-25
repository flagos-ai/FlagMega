# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the deterministic round-robin pytest shard selector."""

from __future__ import annotations

import pytest

from tests.conftest import _parse_shard


def test_parse_shard_accepts_empty_and_valid_specs():
    assert _parse_shard("") is None
    assert _parse_shard("   ") is None
    assert _parse_shard("1/1") == (1, 1)
    assert _parse_shard("1/4") == (1, 4)
    assert _parse_shard("4/4") == (4, 4)


@pytest.mark.parametrize("raw", ["0/4", "5/4", "1/0", "1", "a/b", "1/2/3", "-1/4"])
def test_parse_shard_rejects_invalid_specs(raw):
    with pytest.raises(pytest.UsageError):
        _parse_shard(raw)
