# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Semantic compiler boundaries and their checkpoint contracts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from flagmega.compiler.core.passes.core import macro_graph, macro_lowering
from flagmega.compiler.core.passes.core.pipeline import TargetHooks
from flagmega.contracts.target import TargetPlugin
from flagmega.errors import StageError
from flagmega.ir import IRModule, ProvenanceRecord, verify_module


@dataclass(frozen=True)
class Stage:
    name: str
    input_stage: str
    output_stage: str
    transform: Callable
    output_dialect: str | None = None
    selection_point: bool = False
    compatible_input_stages: frozenset[str] = frozenset()
    resumable_selection: bool = False
    target_extension: bool = False

    def accepts(self, module_stage: str) -> bool:
        return module_stage == self.input_stage or module_stage in self.compatible_input_stages

    def run_artifact(self, *args, **kwargs):
        if self.output_dialect != "artifact":
            raise StageError(f"Stage {self.name!r} requires a Python IR checkpoint.")
        return self.transform(*args, **kwargs)

    def run(
        self, module: IRModule, target: TargetPlugin, *, require_adapter_free: bool = False,
        codegen_backend=None, transform_options=None, pause=False,
    ) -> IRModule:
        if self.output_dialect == "artifact":
            raise StageError(f"Stage {self.name!r} requires an artifact output directory.", stage=module.stage)
        pending = module.metadata.get(macro_graph.PENDING)
        continuation = self.resumable_selection and module.stage == self.output_stage and pending
        if not (self.accepts(module.stage) or continuation):
            raise StageError(f"Stage {self.name!r} requires {self.input_stage!r}, got {module.stage!r}.",
                             stage=module.stage)
        verify_module(module)
        original_hash = module.semantic_hash
        previous = next((stage for stage in builtin_stages.stages
                         if stage.output_stage == module.stage and stage.resumable_selection), None)
        hooks = (
            TargetHooks(target)
            if (self in builtin_stages.stages or self in target_extension_stages.stages)
            else None
        )
        if pending and previous is not None and previous != self:
            module = previous.run(module, target, require_adapter_free=require_adapter_free,
                                  codegen_backend=codegen_backend)
        options = dict(transform_options or {})
        if self.resumable_selection:
            options["pause"] = pause
        if self.name == "schedule-kernels":
            options["backend"] = codegen_backend
        if self.name in {"distribute", "fuse-regions"}:
            options["require_adapter_free"] = require_adapter_free
        result = (self.transform(module, target, **options) if hooks is None
                  else self.transform(module, target, hooks, **options))
        result = replace(
            result, stage=self.output_stage, dialect=self.output_dialect or result.dialect,
            provenance=(*result.provenance, ProvenanceRecord(
                self.output_stage, original_hash, f"flagmega.stage:{self.name}",
            )),
        )
        verify_module(result, expected_stage=self.output_stage, expected_dialect=self.output_dialect)
        target.verify_ir(result)
        return result


class StageRegistry:
    def __init__(self, stages=()):
        self._stages = {}
        for stage in stages:
            self.register(stage)

    def register(self, stage: Stage) -> None:
        if stage.name in self._stages:
            raise ValueError(f"Stage {stage.name!r} is already registered.")
        self._stages[stage.name] = stage

    def get(self, name: str) -> Stage:
        try:
            return self._stages[name]
        except KeyError as error:
            raise StageError(f"Unknown FlagMega stage {name!r}; available: {sorted(self._stages)}") from error

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._stages))

    @property
    def stages(self) -> tuple[Stage, ...]:
        return tuple(self._stages.values())

    def copy(self) -> StageRegistry:
        return StageRegistry(self.stages)


builtin_stages = StageRegistry()
target_extension_stages = StageRegistry()
register_stage = builtin_stages.register
register_target_extension_stage = target_extension_stages.register
get_stage = builtin_stages.get
get_target_extension_stage = target_extension_stages.get
stage_names = builtin_stages.names


def next_stage(module_stage: str) -> Stage | None:
    return next((stage for stage in builtin_stages.stages if stage.accepts(module_stage)), None)


register_stage(Stage("canonicalize", "imported", "canonicalize", macro_graph.canonicalize, output_dialect="high_level"))
register_stage(Stage(
    "refine-buckets", "canonicalize", "refine-buckets", macro_graph.refine_buckets, output_dialect="high_level",
))
register_stage(Stage(
    "rewrite-graph", "refine-buckets", "rewrite-graph", macro_graph.rewrite_graph, output_dialect="high_level",
))
register_stage(Stage(
    "plan-layout", "rewrite-graph", "plan-layout", macro_graph.plan_layout, output_dialect="high_level",
    selection_point=True, resumable_selection=True,
))
register_stage(Stage(
    "distribute", "plan-layout", "distribute", macro_graph.distribute, output_dialect="high_level",
    selection_point=True, resumable_selection=True,
))
register_stage(Stage(
    "fuse-regions", "distribute", "fuse-regions", macro_lowering.fuse_regions, output_dialect="high_level",
    selection_point=True,
))
register_target_extension_stage(Stage(
    "plan-dispatch", "fuse-regions", "plan-dispatch", macro_lowering.plan_dispatch,
    output_dialect="high_level", target_extension=True,
))
register_stage(Stage("lower-tir", "fuse-regions", "lower-tir", macro_lowering.lower_tir, output_dialect="semantic_tir"))
register_stage(Stage(
    "schedule-kernels", "lower-tir", "schedule-kernels", macro_lowering.schedule_kernels, output_dialect="semantic_tir",
    selection_point=True, resumable_selection=True,
))
register_stage(Stage(
    "bufferize", "schedule-kernels", "bufferize", macro_lowering.bufferize, output_dialect="bufferized_tir",
))
# The synchronized checkpoint is the input schema consumed by both code generators.
register_stage(Stage(
    "schedule-sync", "bufferize", "bufferized_tir", macro_lowering.schedule_sync, output_dialect="bufferized_tir",
))


def _emit_code(write: Callable):
    return write()


def _package(path, *, verify: Callable):
    verify(path)
    return path


register_stage(Stage(
    "emit-code", "bufferized_tir", "emit-code", _emit_code, output_dialect="artifact",
))
register_stage(Stage("package", "emit-code", "package", _package, output_dialect="artifact"))
