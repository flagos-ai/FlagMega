# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Input-specific physical scopes must reach both selected-TIR paths."""


import pytest
from flagmega import ir as fm
from flagmega.errors import IRVerificationError
from flagmega.ir.core.memory_effect import implementation_memory_effect



def test_named_inferred_scope_retains_the_op_requirement_and_none_stays_none():
    facts = {"source_memory_scope": "device", "source_memory_scopes": {"value": "inferred"}}
    kwargs = {"parameter_name": "value", "input_names": ("value", )}
    assert implementation_memory_effect(fm.MemoryEffect.CHIP_READ, facts, **kwargs) == fm.MemoryEffect.CHIP_READ
    assert implementation_memory_effect(fm.MemoryEffect.NONE, facts, **kwargs) == fm.MemoryEffect.NONE


@pytest.mark.parametrize("kwargs", [{}, {"input_names": ("value", )}])
def test_named_scopes_cannot_silently_omit_the_input_schema_or_name(kwargs):
    with pytest.raises(IRVerificationError, match="source_memory_scopes"):
        implementation_memory_effect(fm.MemoryEffect.READ, {"source_memory_scopes": {"value": "block"}}, **kwargs)
