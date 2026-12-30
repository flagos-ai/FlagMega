# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Memory effects on deferred gated delta net updates."""


def test_gdn_deferred_updates_memory_effect():
    from flagmega.ir.core.memory_effect import MemoryEffect
    from flagmega.ir.core.model import RefType, tensor_type
    from flagmega.ir.ops.nn.recurrent.gated_delta_net import GatedDeltaNet
    from flagmega.ir.schemas.states.gdn import GDN_UPDATES_REF

    updates_ref = RefType(GDN_UPDATES_REF, (("recurrent", tensor_type("float32", (1, 4, 32, 260))),))
    eff = GatedDeltaNet.input_memory_effect(GatedDeltaNet.state_out, updates_ref)
    assert eff == MemoryEffect.for_fields(recurrent=MemoryEffect.READ_WRITE)
