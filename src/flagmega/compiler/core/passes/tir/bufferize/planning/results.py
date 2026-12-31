# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind nested invocation results to caller-owned storage."""

from __future__ import annotations

from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import (
    _descriptor_matches_type as _descriptor_matches_type,
)
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _leaf_types as _leaf_types
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import (
    _top_level_leaf_indices as _top_level_leaf_indices,
)
from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import AliasKind


class CallResultPlanning:
    def _bind_call_results(
        self,
        callee_plan,
        node,
        is_loop,
        callee_name,
        function,
        alias_results,
        index,
        last_use,
        get_item_users,
        output_leaf_ids,
        view_results,
        function_argument_leaves,
    ):
        actual_results = []
        ids = []
        formal_results = [value for _, values in callee_plan.outputs for value in values]
        result_leaves = _leaf_types(node.id + ".yield" if is_loop else node.id, node.type)
        result_top_fields = _top_level_leaf_indices(node.type)
        if len(formal_results) != len(result_leaves):
            raise IRVerificationError(
                f"Call {node.id!r} result arity does not match @{callee_name}.",
                stage=self.module.stage,
                node_id=node.id,
            )
        bank_gather = False
        if self.expert_bank is not None and function.name == self.module.entry and not is_loop:
            from flagmega.compiler.core.passes.tir.bufferize.analysis.call_accesses import outlined_routed_stage

            stage = outlined_routed_stage(self.module, callee_plan)
            bank_gather = stage is not None and stage[0] == "gather"
        for ordinal, ((buffer_id, value_type, field), formal_result) in enumerate(
            zip(result_leaves, formal_results, strict=True)
        ):
            alias = alias_results.get(formal_result)
            # A constant returned by the callee is already materialized in
            # the module's immutable pool. No kernel writes a caller-owned
            # result for it. Preserve that allocation as the call binding,
            # just as an identity result preserves its actual parameter.
            if alias is None and self.descriptors[formal_result].storage == self.rdata_space.name:
                alias = formal_result
            # Distinct output leaves may expose the same produced storage,
            # including a tuple leaf and its sharded/reshaped view.  The
            # callee writes one span, so instantiate that span only once per
            # invocation.  Result/parameter aliases alone do not describe
            # this relation: neither output has to alias a parameter.
            result_view = None
            if alias is None:
                result_span = self.descriptors[formal_result].mem_span
                result_view = next(
                    (
                        actual
                        for formal, actual in actual_results
                        if result_span.must_alias(self.descriptors[formal].mem_span)
                    ),
                    None,
                )
                alias = result_view
            field_index = result_top_fields[ordinal]
            live_end = (
                self._field_live_end(node.id, field_index, index, last_use, get_item_users)
                if field_index is not None
                else last_use[node.id]
            )
            if bank_gather:
                planned = (self._bind_expert_bank_root(function, buffer_id, value_type, "stage_base"),)
            elif alias is not None and _descriptor_matches_type(self.descriptors[alias], value_type):
                planned = (alias,)
            else:
                planned = self._plan_value(
                    function,
                    node.id,
                    value_type,
                    index,
                    live_end,
                    set() if is_loop else output_leaf_ids,
                    prefix=buffer_id,
                    field=field,
                    alias=alias,
                    reinterpret=formal_result in view_results or result_view is not None,
                    alias_kind=(
                        AliasKind.VIEW
                        if formal_result in view_results or result_view is not None
                        else AliasKind.RESULT
                        if alias is not None
                        else None
                    ),
                    role=(
                        "function_argument"
                        if ordinal in function_argument_leaves.get(node.id, ())
                        else "call_result_alias"
                        if alias is not None
                        else None
                    ),
                    memory_space=(None if result_view is not None else self._temporary_memory_space(node)),
                    distributed_storage_kind=(self.descriptors[formal_result].distributed_storage_kind),
                    distributed_backing_type=(self.descriptors[formal_result].distributed_backing_type),
                )
            ids.extend(planned)
            if len(planned) != 1:
                raise IRVerificationError("Nested call result ABI leaves are not supported.")
            self._verify_call_argument_physical_abi(node.id, formal_result, planned[0])
            actual_results.append((formal_result, planned[0]))
        return actual_results, ids, formal_results
