# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton pipeline leaf calls."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.programs.pipeline.leaf_channels import _materialize_leaf_channels
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _Context as _Context
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _identifier as _identifier
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _triton_dtype as _triton_dtype
from flagmega.errors import CodegenError
from flagmega.ir import PrimFunctionCall


class PipelineLeafCalls:
    def _leaf_stage(
        self,
        context: _Context,
        call: PrimFunctionCall,
        event: Mapping[str, object],
    ) -> dict[str, object]:
        key = (*context.call_path, call.call_id)
        existing = self.stage_by_key.get(key)
        if existing is not None:
            return existing
        encoded = next(
            value for value in self.encoded_calls[context.function_name]
            if str(value["call"]) == call.call_id
        )
        contract = encoded.get("pipeline_contract")
        local_workspaces = encoded.get("shared_workspaces")
        if not isinstance(contract, Mapping) or not isinstance(
            local_workspaces, (tuple, list)
        ):
            raise CodegenError(
                f"Pipeline stage {call.call_id!r} has no encoded resource contract."
            )
        channels = contract.get("channels")
        prepared_channels = encoded.get("pipeline_channels")
        consumer_workspace_indices = contract.get(
            "consumer_shared_workspace_indices", ()
        )
        if (
            not isinstance(channels, (tuple, list))
            or not channels
            or not isinstance(prepared_channels, (tuple, list))
            or len(prepared_channels) != len(channels)
        ):
            raise CodegenError(
                "A transfer-pipelined source stage must expose matching typed "
                "and prepared channels."
            )
        if not isinstance(consumer_workspace_indices, (tuple, list)):
            raise CodegenError(
                "Transfer-pipeline consumer Shared workspace indices must be a sequence."
            )
        if len(local_workspaces) != len(call.shared_workspace_buffers):
            raise CodegenError(
                f"Pipeline stage {call.call_id!r} Shared ABI arity differs from "
                "its caller-owned buffers."
            )
        actual_buffers = tuple(
            context.shared_by_name.get(value.name, value)
            for value in call.shared_workspace_buffers
        )
        workspaces = []
        stem = _identifier("__".join(key))
        for index, (local, actual) in enumerate(zip(
            local_workspaces, actual_buffers, strict=True
        )):
            shape = tuple(int(value) for value in local["shape"])
            actual_shape = tuple(value.fixed_value for value in actual.dimensions)
            if shape != actual_shape or str(local["dtype"]) != actual.elem_type.value:
                raise CodegenError(
                    f"Pipeline stage {call.call_id!r} Shared workspace {index} "
                    "differs from its selected typed descriptor."
                )
            workspaces.append({
                **dict(local),
                "name": str(local["name"]),
                "buffer_name": actual.name,
                "variable": f"_flagmega_{stem}_shared_{index}",
                "dtype": _triton_dtype(actual.elem_type.value),
                "element_type": actual.elem_type.value,
                "shape": actual_shape,
                "strides": tuple(value.fixed_value for value in actual.strides),
                "offset_bytes": actual.mem_span.absolute_start.fixed_value,
                "nbytes": actual.mem_span.size.fixed_value,
                "physical_buffer": actual.mem_span.buffer.id,
                # The view's layout requirement and its allocation's base
                # alignment are distinct, especially after edit/resume.
                "allocation_alignment_bytes": actual.mem_span.buffer.alignment,
                "matrix_compatible": bool(
                    local.get("matrix_compatible", False)
                ),
            })
        raw_capacity = contract.get("capacity")
        capacity = int(
            encoded["num_stages"]
            if raw_capacity is None
            else raw_capacity
        )
        ordinal = len(self.stages)
        channel_plans = []
        owned_indices: set[int] = set()
        _materialize_leaf_channels(
            channels, workspaces, owned_indices, capacity, call, stem, prepared_channels, channel_plans
        )
        try:
            consumer_workspaces = [
                workspaces[int(index)] for index in consumer_workspace_indices
            ]
        except (IndexError, TypeError, ValueError) as error:
            raise CodegenError(
                "Transfer pipeline references an invalid consumer Shared workspace."
            ) from error
        consumer_index_set = {int(value) for value in consumer_workspace_indices}
        if (
            len(consumer_index_set) != len(consumer_workspaces)
            or owned_indices & consumer_index_set
            or owned_indices | consumer_index_set != set(range(len(workspaces)))
        ):
            raise CodegenError(
                "Every Shared workspace must have exactly one transfer-channel "
                "or consumer owner."
            )
        for index, workspace in enumerate(workspaces):
            workspace["pipe_owned"] = index in owned_indices
            workspace["consumer_owned"] = index in consumer_index_set
        auxiliary_plan = self._auxiliary_consumer_plan(
            key,
            encoded,
            channel_plans,
            workspaces,
            consumer_index_set,
        )
        plan = {
            "id": f"stage_{ordinal}_{stem}",
            "call": str(event["call"]),
            "workspaces": workspaces,
            "channels": channel_plans,
            "consumer_workspaces": consumer_workspaces,
            "auxiliary_consumer": auxiliary_plan,
            "producer_warps": int(encoded["producer_warps"]),
            "producer_registers": int(encoded["producer_registers"]),
        }
        self.stages.append(plan)
        self.stage_by_key[key] = plan
        return plan
