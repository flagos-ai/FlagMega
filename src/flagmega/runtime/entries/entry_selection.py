# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select a backend-independent entry interface by its structural TIR ABI."""

from __future__ import annotations

from collections.abc import Callable

from flagmega.errors import ArtifactError
from flagmega.ir import DType, RefType, TensorType, TupleType, logical_type, tensor_type
from flagmega.ir.schemas.states.gdn import is_ragged_gdn_type
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type
from flagmega.runtime.core.tensor_abi import _named_tensor_outputs, _output_by_dtype
from flagmega.runtime.entries.composite_entry import CompositeModelEntry, _is_composite_model_entry
from flagmega.runtime.entries.paged_entries import (
    PagedAttentionLayerEntry,
    PagedAttentionModelEntry,
    PagedAttentionPrefillEntry,
)
from flagmega.runtime.entries.tensor_entries import GatedDeltaNetEntry, SingleTensorEntry

EntryMatcher = Callable[[object], type | None]
EntrySuppressor = Callable[[object], bool]

_ENTRY_MATCHERS: list[EntryMatcher] = []
_ENTRY_SUPPRESSORS: list[EntrySuppressor] = []
_BUILTIN_ENTRIES_REGISTERED = False


def register_entry_matcher(matcher: EntryMatcher) -> None:
    if matcher not in _ENTRY_MATCHERS:
        _ENTRY_MATCHERS.append(matcher)


def register_entry_suppressor(predicate: EntrySuppressor) -> None:
    if predicate not in _ENTRY_SUPPRESSORS:
        _ENTRY_SUPPRESSORS.append(predicate)


def _ensure_builtin_entry_matchers() -> None:
    global _BUILTIN_ENTRIES_REGISTERED
    if _BUILTIN_ENTRIES_REGISTERED:
        return
    _BUILTIN_ENTRIES_REGISTERED = True
    from flagmega.runtime.host_staged.loader import register_host_staged_entry
    from flagmega.runtime.offload.runtime_extension import register_expert_bank_extension

    register_host_staged_entry()
    register_expert_bank_extension()


def _paged_attention_interface(tensor_outputs, tokens):
    if tokens > 1:
        # The prefill ABI is structural too: last-token row logits only.
        try:
            _, logits_type = _output_by_dtype(tensor_outputs, DType.FLOAT32)
        except ArtifactError:
            return None
        if len(tensor_outputs) == 1 and logits_type.rank == 2 and logits_type.shape[0].is_fixed \
                and logits_type.shape[0].fixed_value == 1:
            return PagedAttentionPrefillEntry
        return None
    return (
        PagedAttentionModelEntry
        if len(tensor_outputs) == 2
        else PagedAttentionLayerEntry
    )


def _match_registered_entry(ir_module) -> tuple[bool, type | None]:
    _ensure_builtin_entry_matchers()
    for matcher in _ENTRY_MATCHERS:
        matched = matcher(ir_module)
        if matched is not None:
            return True, matched
    if any(suppressor(ir_module) for suppressor in _ENTRY_SUPPRESSORS):
        return True, None
    return False, None


def entry_interface(ir_module):
    """Return the backend-independent invocation interface for an entry."""
    handled, matched = _match_registered_entry(ir_module)
    if handled:
        return matched
    function = ir_module.function_map[ir_module.entry]
    if _is_composite_model_entry(ir_module):
        return CompositeModelEntry
    if any(
        isinstance(ir_module.node_map[value].type, TupleType)
        for value in (*function.parameters, *function.outputs)
    ):
        # Aggregate entries expose flattened buffers through the general ABI.
        # Tensor/state convenience adapters require top-level named tensors;
        # a one-leaf tuple is still an aggregate, not a scalar tensor result.
        return None
    reference_types = tuple(
        ir_module.node_map[value].type
        for value in function.parameters
        if isinstance(ir_module.node_map[value].type, RefType)
    )
    tokens = 1
    if reference_types:
        tensors = tuple(ir_module.node_map[value] for value in function.parameters
                        if not isinstance(ir_module.node_map[value].type, RefType))
        # State field names alone do not establish the convenience ABI. These
        # wrappers accept int32 token vectors, not arbitrary tensors. The
        # paged-attention entries carry several (input_ids, positions,
        # logits_indices); a multi-token chunk is the prefill adapter's logits
        # entry. Other entries expose the kernel through the raw ABI.
        token_types = tuple(logical_type(node.type) for node in tensors)
        if not token_types or any(
            not isinstance(token_type, TensorType)
            or token_type.dtype != DType.INT32
            or len(token_type.shape) != 1
            or not all(axis.is_fixed for axis in token_type.shape)
            or token_type.shape[0].fixed_value < 1
            for token_type in token_types
        ):
            return None
        tokens = token_types[0].shape[0].fixed_value
        scalar_token = tokens == 1
        if len(reference_types) == 1 and is_ragged_paged_type(reference_types[0]):
            names = tuple(node.attrs.get("name") for node in tensors)
            if not scalar_token or names not in {
                ("input_ids", "positions"), ("input_ids", "positions", "logits_indices"),
            }:
                return None
            fields = dict(reference_types[0].fields)
            if any(fields[key].shape != tensor_type(DType.INT32, (1,)).shape
                   for key in ("seq_lens", "slot_mapping")):
                return None
    reference_fields = (
        frozenset(name for name, _ in reference_types[0].fields)
        if len(reference_types) == 1
        else frozenset()
    )
    if reference_fields != {
        "kv_caches",
        "query_start_loc",
        "seq_lens",
        "slot_mapping",
        "block_table",
    } and tokens != 1:
        return None
    if reference_fields == {"convolution", "recurrent"}:
        return GatedDeltaNetEntry
    if len(reference_types) == 1 and is_ragged_gdn_type(reference_types[0]):
        state_slots = dict(reference_types[0].fields)["state_slots"]
        if state_slots.shape == tensor_type(DType.INT32, (1,)).shape:
            return GatedDeltaNetEntry
    if reference_fields == {
        "kv_caches",
        "query_start_loc",
        "seq_lens",
        "slot_mapping",
        "block_table",
    }:
        tensor_outputs = _named_tensor_outputs(ir_module)
        return _paged_attention_interface(tensor_outputs, tokens)
    if not reference_types and len(_named_tensor_outputs(ir_module)) == 1:
        parameter_types = tuple(
            logical_type(ir_module.node_map[value].type)
            for value in function.parameters
        )
        if all(isinstance(value, TensorType) for value in parameter_types):
            return SingleTensorEntry
    return None
