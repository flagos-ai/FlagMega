# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton pipeline stage events."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _Context as _Context
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _static_bound as _static_bound
from flagmega.errors import CodegenError
from flagmega.ir import KernelInvoke, PipelineStage, PrimFunctionCall


class PipelineStageEvents:
    def _visit_pipeline_stage(self, role, statement, output, context, region_path):
        if (role == "producer" and self.incoming_readiness is not None
                and statement.operation.call_id == self.incoming_readiness.before_call_id):
            output.append({
                "kind": "handoff", "endpoint": "_flagmega_incoming_source_reader",
                "action": "wait", "release": False, "deferred_release": False,
                "index": "0", "wrap_around": False, "acquire": False,
            })
            self.incoming_readiness_uses += 1
        before = len(self.stages)
        before_events = len(output)
        self._visit_stage(
            statement, role, context, region_path, output
        )
        key = (*region_path, statement.stage_id)
        if role == "consumer":
            leaves = tuple(
                str(value["id"]) for value in self.stages[before:]
            )
            if not leaves:
                # A nested stage may reference leaf stages already
                # registered by an equivalent path only in malformed IR.
                raise CodegenError(
                    f"Pipeline stage {statement.stage_id!r} produced no "
                    "leaf transfer stages."
                )
            # A nested pipeline function exports only pipe endpoints
            # whose lifetimes remain open at its boundary. Drains in
            # the callee have already consumed their endpoints and
            # must not be repeated when the caller drains the
            # enclosing PipelineStage. This matches nncase's
            # PipelineDeviceFunctionInterface residual drain ABI.
            internally_drained: set[str] = set()
            for event in output[before_events:]:
                internally_drained.update(event.get("drained_stages", ()))
                if event["kind"] != "drain":
                    continue
                inner_key = tuple(
                    str(value) for value in event["logical_stage"]
                )
                try:
                    internally_drained.update(
                        self.logical_stage_leaves[inner_key]
                    )
                except KeyError as error:
                    raise CodegenError(
                        "Nested pipeline drain references an unknown "
                        f"logical stage {inner_key}."
                    ) from error
            self.logical_stage_leaves[key] = tuple(
                leaf for leaf in leaves
                if leaf not in internally_drained
            )

    def _visit_stage(
        self,
        stage: PipelineStage,
        role: str,
        context: _Context,
        region_path: tuple[str, ...],
        output: list[dict[str, object]],
    ) -> None:
        operation = stage.operation
        if not isinstance(operation, (PrimFunctionCall, KernelInvoke)):
            raise CodegenError(
                "Entry pipeline source generation expects materialized "
                "PrimFunctionCall stages."
            )
        incoming_reader = None
        if stage.source_readiness is not None:
            if self.in_loop:
                raise CodegenError("Imported readiness does not support repeated call epochs.")
            incoming_reader = self._handoff(
                (*region_path, stage.source_readiness.handoff_id))["reader_name"]
        self._visit_call(operation, role, context, output, staged=True,
                         source_readiness=stage.source_readiness, incoming_reader=incoming_reader)

    @staticmethod
    def _static_bound(value):
        return _static_bound(value)
