# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Register builtin encoders and lower bufferized Triton call operands."""


from flagmega.abi.package.call_encoding import call_metadata as call_metadata
from flagmega.abi.package.call_encoding import encoder_arguments as encoder_arguments
from flagmega.compiler.core.codegen.triton.families.bindings.attention.attention import (
    _cache_update_call as _cache_update_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.attention import (
    _ordinary_paged_attention_call as _ordinary_paged_attention_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.attention import (
    _paged_attention_combine_call as _paged_attention_combine_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.attention import (
    _paged_attention_partial_call as _paged_attention_partial_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.attention.attention import (
    _rotary_embedding_call as _rotary_embedding_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import _FAMILY_ENCODERS as _FAMILY_ENCODERS
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _MAX_OWNER_LOCAL_ROWS as _MAX_OWNER_LOCAL_ROWS,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _access_in_result_domain as _access_in_result_domain,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _ascend_encoder_arguments as _ascend_encoder_arguments,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _bind_explicit_task_recipe as _bind_explicit_task_recipe,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _bind_rendered_operands as _bind_rendered_operands,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _bind_transfer_pipeline_parameters as _bind_transfer_pipeline_parameters,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import _buffer as _buffer
from flagmega.compiler.core.codegen.triton.families.bindings.common import _buffers as _buffers
from flagmega.compiler.core.codegen.triton.families.bindings.common import _call_metadata as _call_metadata
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _call_runtime_arguments as _call_runtime_arguments,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import _encoder_arguments as _encoder_arguments
from flagmega.compiler.core.codegen.triton.families.bindings.common import _next_power_of_two as _next_power_of_two
from flagmega.compiler.core.codegen.triton.families.bindings.common import _parameter as _parameter
from flagmega.compiler.core.codegen.triton.families.bindings.common import _pointer as _pointer
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _same_suffix_local_mapping as _same_suffix_local_mapping,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import _scalar_expression as _scalar_expression
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _scalar_last_axis_domain as _scalar_last_axis_domain,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import _scalar_local_domain as _scalar_local_domain
from flagmega.compiler.core.codegen.triton.families.bindings.common import _static_shape as _static_shape
from flagmega.compiler.core.codegen.triton.families.bindings.common import _triton_dtype as _triton_dtype
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _unflattened_coordinates as _unflattened_coordinates,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import bind_active_shape
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    register_family_encoder as register_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    supports_vectorized_q8 as supports_vectorized_q8,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing import _boxing_call as _boxing_call
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing import (
    _canonical_writer_active as _canonical_writer_active,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing import (
    _compact_source_coordinates as _compact_source_coordinates,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing import (
    _cross_chip_partial_source as _cross_chip_partial_source,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing import (
    _distributed_unique_writer_active as _distributed_unique_writer_active,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing import (
    _exclusive_participation_active as _exclusive_participation_active,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing import (
    _linear_owner_expression as _linear_owner_expression,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing import (
    _mesh_coordinate as _mesh_coordinate,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing import (
    _partial_group_owner_expression as _partial_group_owner_expression,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing import (
    _partial_group_owner_expression_for_axes as _partial_group_owner_expression_for_axes,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing import (
    _physical_component_owner as _physical_component_owner,
)
from flagmega.compiler.core.codegen.triton.families.bindings.matmul.matmul import (
    _dense_matmul_call as _dense_matmul_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.matmul.matmul import (
    _k_major_n8_k16_k_contiguity as _k_major_n8_k16_k_contiguity,
)
from flagmega.compiler.core.codegen.triton.families.bindings.recurrent import (
    _gdn_convolution_call as _gdn_convolution_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.sampling import _greedy_sample_call as _greedy_sample_call
from flagmega.compiler.core.codegen.triton.families.bindings.tensor import broadcast_to_call as broadcast_to_call
from flagmega.compiler.core.codegen.triton.families.bindings.tensor import concat_call as concat_call
from flagmega.compiler.core.codegen.triton.families.bindings.tensor import gather_call as gather_call
from flagmega.compiler.core.codegen.triton.families.bindings.tensor import (
    tensor_transform_call as tensor_transform_call,
)
from flagmega.compiler.core.codegen.triton.families.bindings.tensor import vector_relayout_call as vector_relayout_call
from flagmega.compiler.core.codegen.triton.families.elementwise import _elementwise_call as _elementwise_call
from flagmega.compiler.core.codegen.triton.families.embedding import _embedding_call as _embedding_call
from flagmega.compiler.core.codegen.triton.families.norm import _rms_norm_call as _rms_norm_call
from flagmega.compiler.core.codegen.triton.families.norm import l2_normalization_call as l2_normalization_call
from flagmega.compiler.core.codegen.triton.families.reduce import reduce_sum_call as reduce_sum_call
from flagmega.compiler.core.codegen.triton.families.reduce import softmax_call as softmax_call
from flagmega.compiler.core.codegen.triton.families.reduce import top_k_call as top_k_call
from flagmega.errors import CodegenError as CodegenError

_ENCODERS_LOADED = False


def ensure_triton_family_encoders_loaded() -> None:
    """Discover and import every Triton family binding module to populate built-in encoders."""
    global _ENCODERS_LOADED
    if _ENCODERS_LOADED:
        return
    from importlib import import_module
    from pathlib import Path

    from flagmega.compiler.core.codegen.triton.families.selection import ensure_triton_candidate_providers_loaded

    ensure_triton_candidate_providers_loaded()
    bindings_root = Path(__file__).resolve().parent.parent / "families" / "bindings"
    bindings_pkg = "flagmega.compiler.core.codegen.triton.families.bindings"
    for path in sorted(bindings_root.rglob("*.py")):
        if path.name.startswith("_") or "platforms" in path.relative_to(bindings_root).parts:
            continue
        rel = path.relative_to(bindings_root).with_suffix("")
        import_module(f"{bindings_pkg}.{'.'.join(rel.parts)}")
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
        if family in {
            "sparse_experts_gate_up", "sparse_experts_down", "sparse_experts_dispatch", "sparse_experts_weighted_sum",
        } and "task_mapping" in raw["parameters"]:
            encoder_raw = {**encoder_raw, "platform": platform}
        if family == "dsa_paged_attention" and (
            raw["parameters"].get("corex_decode_heads") is True
            or raw["variant"] == "bi_v150_decode_phased"
        ):
            encoder_raw = {**encoder_raw, "platform": platform}
        if platform == "iluvatar" and (
            family in {
                "dense_matmul", "elementwise", "reduce_sum", "gdn_convolution",  "slice",
                  "staged_routing",
            }
            and "task_mapping" in raw["parameters"]
        ):
            encoder_raw = {**encoder_raw, "platform": platform}
        if platform == "ascend":
            encoder_raw = {
                **_ascend_encoder_arguments(encoder_raw),
                "kv_cache_token_row_fastpath": True,
                "kv_cache_round_f32_slots": True,
            }
        elif platform is not None:
            encoder_raw = {**encoder_raw, "platform": platform}
        call.update(encoder(encoder_raw))
        _bind_explicit_task_recipe(call, raw)
        call["participation_active"] = _exclusive_participation_active(raw)
        _bind_rendered_operands(call, raw, family)
        calls.append(call)
    return calls
__all__ = ["prepare_kernel_calls", "register_family_encoder", "supports_vectorized_q8"]
