# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.compiler.core.codegen.categories import KERNEL_FAMILY_CATEGORIES
from flagmega.compiler.core.codegen.triton.families.selection.loader import (
    portable_triton_implementation_model,
)
from flagmega.compiler.core.codegen.triton.templates import (
    KernelTemplateSpec,
    TritonTemplateRegistry,
)

_ATTENTION_FAMILIES = frozenset({
    "rotary_embedding",
    "update_paged_attention_kv_cache",
    "paged_attention_split",
    "paged_attention_partial",
    "paged_attention_combine",
})


def _portable_attention_implementations():
    model = portable_triton_implementation_model()
    return tuple(
        impl for impl in model.implementations
        if impl.family in _ATTENTION_FAMILIES and impl.facts.get("portable_triton") is True
    )


def test_attention_catalog_is_target_neutral_and_has_real_generic_templates():
    implementations = _portable_attention_implementations()

    assert {"rotary_embedding", "update_paged_attention_kv_cache"} <= {value.family for value in implementations}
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


def test_model_preserves_portable_attention_implementations_and_priorities():
    portable = {value.id: value for value in _portable_attention_implementations()}
    model = portable_triton_implementation_model()

    for implementation_id, implementation in portable.items():
        assert model.implementation(implementation_id) == implementation
        assert implementation.priority > 0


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
        for implementation in _portable_attention_implementations()
    }

    # Rank-zero TIR controls are lowered through the scalar ABI.  Loading them
    # as pointers makes literal/folded controls fail during Triton AST lowering.
    update = rendered["update_paged_attention_kv_cache"]
    assert "tl.load(layer_id)" not in update
    assert "tl.load(advance_sequence" not in update
