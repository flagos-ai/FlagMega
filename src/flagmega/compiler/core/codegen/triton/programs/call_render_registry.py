# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Register builtin encoders and lower bufferized Triton call operands."""

from __future__ import annotations

from flagmega.abi.package.call_encoding import call_metadata as call_metadata
from flagmega.abi.package.call_encoding import encoder_arguments as encoder_arguments
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _FAMILY_ENCODERS as _FAMILY_ENCODERS,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _ascend_encoder_arguments,
    _bind_explicit_task_recipe,
    _bind_rendered_operands,
    bind_active_shape,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    register_family_encoder as register_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    supports_vectorized_q8 as supports_vectorized_q8,
)
from flagmega.compiler.core.codegen.triton.layout.distributed import _exclusive_participation_active
from flagmega.errors import CodegenError as CodegenError

_ENCODERS_LOADED = False


def ensure_triton_family_encoders_loaded() -> None:
    """Discover and import every op Triton codegen module to populate built-in encoders."""
    global _ENCODERS_LOADED
    if _ENCODERS_LOADED:
        return
    from flagmega.compiler.core.codegen.triton.families.selection import ensure_triton_candidate_providers_loaded
    from flagmega.compiler.ops import ensure_triton_op_codegen_loaded

    ensure_triton_op_codegen_loaded()
    ensure_triton_candidate_providers_loaded()
    _ENCODERS_LOADED = True


ensure_triton_family_encoders_loaded()


def prepare_kernel_calls(
    raw_calls,
    *,
    function_name: str,
    readonly_device_views=None,
    owned_pool_origins=None,
    platform=None,
    runtime_dimensions=None,
) -> list[dict[str, object]]:
    """Lower bufferized PrimFunction calls to structured template operands."""

    ensure_triton_family_encoders_loaded()
    calls: list[dict[str, object]] = []
    for ordinal, raw in enumerate(raw_calls):
        call = call_metadata(raw, function_name, ordinal)
        family = call["family"]
        encoder = _FAMILY_ENCODERS.get(family)
        if encoder is None:
            raise CodegenError(f"TIR call {call['call']!r} has no renderer for {family}/{call['variant']}.")
        encoder_raw = encoder_arguments(raw, family, owned_pool_origins, readonly_device_views)
        if runtime_dimensions:
            encoder_raw = {
                **encoder_raw,
                "dynamic_active_prefix": True,
                **{
                    group: [
                        {**parameter, "buffers": [
                            {**binding, "abi": bind_active_shape(binding["abi"], runtime_dimensions)}
                            for binding in parameter["buffers"]
                        ]}
                        for parameter in encoder_raw[group]
                    ]
                    for group in ("inputs", "outputs", "workspaces")
                },
            }
            call["arguments"].extend(runtime_dimensions.values())
            call["signature"] = ", ".join(call["arguments"])
        if platform == "ascend":
            encoder_raw = {
                **_ascend_encoder_arguments(encoder_raw),
                "kv_cache_token_row_fastpath": True,
                "kv_cache_round_f32_slots": True,
                "kv_cache_forbid_quantized_or_pooled": True,
            }
        elif platform is not None:
            encoder_raw = {**encoder_raw, "platform": platform}
        call.update(encoder(encoder_raw))
        _bind_explicit_task_recipe(call, raw)
        call["participation_active"] = _exclusive_participation_active(raw)
        _bind_rendered_operands(call, raw, family)
        _bind_typed_source_roots(call, encoder_raw)
        calls.append(call)
    return calls


def _bind_typed_source_roots(call, encoder_raw) -> None:
    typed_roots: list[str] = []
    typed_pool_arguments: set[str] = set()
    for group in ("inputs", "outputs", "workspaces"):
        for formal in encoder_raw.get(group, ()):
            for binding in formal.get("buffers", ()):
                abi = binding.get("abi", {})
                root = abi.get("source_root_argument")
                if isinstance(root, str) and root not in typed_roots:
                    typed_roots.append(root)
                if isinstance(root, str) and abi.get("pooled") is True:
                    typed_pool_arguments.add(str(binding.get("runtime_argument", "")))
    if typed_roots:
        call["arguments"] = [
            *(argument for argument in call["arguments"] if argument not in typed_pool_arguments),
            *(root for root in typed_roots if root not in call["arguments"]),
        ]
        call["signature"] = ", ".join(call["arguments"])


__all__ = [
    "ensure_triton_family_encoders_loaded",
    "prepare_kernel_calls",
    "register_family_encoder",
    "supports_vectorized_q8",
]
