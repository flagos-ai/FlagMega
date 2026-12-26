# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm


def test_obsolete_matmul_combine_identity_is_not_registered():
    with pytest.raises(KeyError, match="No FlagMega op definition is registered"):
        fm.get_definition("ftt.matmul_norm_stats_combine")
    assert not hasattr(fm.F.ftt, "matmul_norm_stats_combine")
