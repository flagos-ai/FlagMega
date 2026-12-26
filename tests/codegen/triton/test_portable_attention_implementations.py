# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.categories import KERNEL_FAMILY_CATEGORIES
from flagmega.codegen.triton.catalogs.portable import portable_attention_implementations, portable_attention_preferences
from flagmega.codegen.triton.templates import (
    KernelTemplateSpec,
    TritonTemplateRegistry,
)
from flagmega.codegen.triton.catalogs.core import (
    portable_triton_implementation_model, )


def test_attention_catalog_is_target_neutral_and_has_real_generic_templates():
    implementations = portable_attention_implementations()
    preferences = portable_attention_preferences()

    assert {value.family for value in implementations} == set(preferences)
    assert {"rotary_embedding", "update_paged_attention_kv_cache"} <= preferences.keys()
    assert all(value.facts["portable_triton"] is True for value in implementations)
    registry = TritonTemplateRegistry()
    for implementation in implementations:
        spec = KernelTemplateSpec(
            implementation.family,
            implementation.variant,
            "nvidia",
            "sm90",
        )
        category = KERNEL_FAMILY_CATEGORIES[implementation.family]
        family = implementation.family
        assert registry.resolve(spec) == f"kernels/{category}/{family}/{implementation.variant}.py.jinja"
        rendered = registry.render_kernel(spec, {"render_calls": ()}).source
        compile(rendered, f"{implementation.family}.py", "exec")


def test_model_preserves_portable_attention_implementations_and_preferences():
    portable = {value.id: value for value in portable_attention_implementations()}
    model = portable_triton_implementation_model()

    for implementation_id, implementation in portable.items():
        assert model.implementation(implementation_id) == implementation
        assert implementation_id in model.preferences[implementation.family]

    # A physical target may prefer a legal specialized implementation, but
    # composing it must preserve every portable fallback and its relative
    # order.  Requiring a portable candidate to remain first would disable
    # target-owned performance selection.
    portable_ids = frozenset(portable)
    for family, expected in portable_attention_preferences().items():
        actual = tuple(implementation_id for implementation_id in model.preferences[family]
                       if implementation_id in portable_ids)
        assert actual == expected


def test_attention_scalar_controls_are_values_not_pointer_operands():
    registry = TritonTemplateRegistry()
    rendered = {
        implementation.family:
        registry.render_kernel(
            KernelTemplateSpec(
                implementation.family,
                implementation.variant,
                "nvidia",
                "sm90",
            ),
            {"render_calls": ()},
        ).source
        for implementation in portable_attention_implementations()
    }

    # Rank-zero TIR controls are lowered through the scalar ABI.  Loading them
    # as pointers makes literal/folded controls fail during Triton AST lowering.
    update = rendered["update_paged_attention_kv_cache"]
    assert "tl.load(layer_id)" not in update
    assert "tl.load(advance_sequence" not in update
