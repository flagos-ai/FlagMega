# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Interruptible FlagMega compiler orchestration."""

from __future__ import annotations

import time
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from flagmega.diagnostics import DiagnosticSession, DumpFlags, StageReport
from flagmega.errors import ReviewRequired, StageError
from flagmega.ir import IRModule, emit_module, load_module, verify_module
from flagmega.targets.metax.compile_options import C550LoweringOptions
from flagmega.options import CompileOptions
from flagmega.passes import (
    PIPELINE_GROUPS,
    FunctionalPass,
    PassManager,
    expand_pipeline_passes,
)
from flagmega.selection import SelectionPlan, apply_plan
from flagmega.stages import get_stage, stage_names
from flagmega.targets import get_target, target_names
from flagmega.passes.auto_distributed.proposal_analysis import PROPOSAL_ANALYSIS
from flagmega.passes.shape_bucket import (
    bind_shape_buckets,
    module_dimension_symbols,
    shape_bucket_declaration,
    shape_bucket_segments,
)


@dataclass(frozen=True)
class CompileResult:
    module: IRModule
    reports: tuple[StageReport, ...]
    checkpoint: Path | None = None


class Compiler:
    def __init__(self, options: CompileOptions | None = None) -> None:
        self.options = options or CompileOptions()
        self.c550 = self.options.c550_lowering or C550LoweringOptions()
        if self.options.effective_dump_flags and self.options.work_dir is None:
            raise StageError("Dump flags require CompileOptions.work_dir (CLI: --work-dir).")
        # Registry entries are shared, while the selected policies and codegen
        # options belong to one compiler invocation.
        self.target = copy(get_target(self.options.target))
        if self.options.topology is not None:
            from flagmega.targets.topology import detect_device_topology_for_target, resolve_device_topology

            configure = getattr(self.target, "with_topology", None)
            if configure is None:
                raise StageError(
                    f"Target {self.target.name!r} does not support explicit device topologies."
                )
            topology = self.options.topology
            profile = (detect_device_topology_for_target(self.target) if topology == "auto"
                       else resolve_device_topology(topology))
            self.target = configure(profile)
        if self.options.target_options is not None:
            self.target = self.target.with_target_options(self.options.target_options)
        if self.options.placement is not None:
            configure = getattr(self.target, "with_placement", None)
            if configure is None:
                raise StageError(
                    f"Target {self.target.name!r} does not support explicit placements."
                )
            self.target = configure(self.options.placement)
        if self.options.codegen_backend == 'triton-tle':
            self.target = self.target.with_tle_lds()
        if self.options.bufferize_opt_level is not None:
            configure = getattr(self.target, "with_bufferize_opt_level", None)
            if configure is None:
                raise StageError(f"Target {self.target.name!r} does not support bufferize optimization levels.")
            self.target = configure(self.options.bufferize_opt_level)
        protocol = self.options.heterogeneous_protocol
        if protocol is not None:
            configure = getattr(self.target, "with_heterogeneous_protocol", None)
            if configure is None:
                raise StageError(f"Target {self.target.name!r} has no heterogeneous planning contract.")
            self.target = configure(protocol)
        if self.c550.metax_compact_rhs:
            self.target.compact_rhs = True
            self.target.compact_rhs_replan = self.c550.metax_compact_rhs_replan
        if self.c550.metax_add_mul_regions:
            self.target.add_mul_regions = True
            self.target.add_register_edge = self.c550.metax_add_register_edge
        if self.options.codegen_backend is not None:
            # Bind after target configuration, which may reconstruct the target.
            self.target.codegen_backend = self.options.codegen_backend
        self.diagnostics = DiagnosticSession(
            self.options.work_dir,
            dump_flags=self.options.effective_dump_flags,
        )
        self._pass_manager_index = 0

    def _verify_bufferize_level(self, module: IRModule) -> None:
        level = self.options.bufferize_opt_level
        plan = module.metadata.get("buffer_plan")
        if level is not None and plan is not None and plan.get("optimization_level", "optimized") != level:
            raise StageError(
                "Changing bufferize optimization level requires resuming before Bufferize; "
                "buffer offsets, call bindings and synchronization must be regenerated.",
                stage=module.stage,
            )

    def _target_for_module(self, module: IRModule):
        configure = getattr(self.target, "for_module", None)
        return self.target if configure is None else configure(module)
    def _bind_triton_tle_options(self, module: IRModule) -> IRModule:
        backend = self.options.codegen_backend or 'triton'
        if backend != 'triton-tle' and module.metadata.get('codegen_backend') != 'triton-tle':
            return module
        desired = {
            'codegen_backend': backend,
            'emit_logits': self.options.emit_logits,
            'metax_readonly_layout': self.c550.metax_readonly_layout,
        }
        if all(module.metadata.get(key) == value for key, value in desired.items()):
            return module
        if module.stage != 'imported' or backend != 'triton-tle':
            raise StageError('Changing the C550 TLE backend or artifact ABI requires imported IR.', stage=module.stage)
        metadata = {**module.metadata, **desired}
        if (module.metadata.get('native_gguf_decode') is not True or self.options.emit_logits
                or module.metadata.get('speculative_decode_phase') is not None):
            return replace(module, metadata=metadata)
        entry = module.function_map[module.entry]
        # The imported native GGUF callable owns the logits, token and persistent state
        # results. Remove the scores from its public type before any TIR planning.
        logits, token, *state = entry.outputs
        from flagmega.ir.distributed_inference import tensor_of
        scores = tensor_of(module.node_map[logits].type)
        sample = tensor_of(module.node_map[token].type)
        vocab = module.metadata.get('vocab_size')
        if (scores.dtype.value != 'float32' or tuple(d.fixed_value for d in scores.shape) != (vocab,)
                or sample.dtype.value != 'int32'):
            raise StageError('C550 TLE requires the imported Qwen4 logits and token output contract.', stage=module.stage)
        entry_updated = replace(entry, outputs=(token, *state))
        return replace(module, metadata=metadata,
                       functions=tuple(entry_updated if f.name == entry.name else f for f in module.functions))

    def run_stage(
        self,
        module: IRModule,
        stage_name: str,
        *,
        plan: SelectionPlan | None = None,
        output: str | Path | None = None,
    ) -> CompileResult:
        verify_module(module)
        module = verify_module(self._bind_triton_tle_options(module))
        self._verify_bufferize_level(module)
        target = self._target_for_module(module)
        if plan is not None:
            module = apply_plan(module, plan)
            verify_module(module)
        stage = get_stage(stage_name)
        started = time.perf_counter()
        manager_name = f"{self._pass_manager_index:02d}_{stage.name}"
        self._pass_manager_index += 1
        pass_manager = PassManager(
            manager_name,
            dumper=self.diagnostics.create_pass_manager_dumper(manager_name),
        )
        pass_manager.add(
            FunctionalPass(
                stage.name,
                lambda value: stage.run(value, target, require_adapter_free=self.options.require_adapter_free)))
        pass_result = pass_manager.run(module)
        result = pass_result.module
        checkpoint = None
        if output is not None:
            checkpoint = emit_module(result, output)
        report = self.diagnostics.record(
            stage_name,
            module,
            result,
            started,
            dump_name=manager_name,
            pass_executions=pass_result.executions,
        )
        if stage.selection_point and self.options.require_review:
            raise ReviewRequired(
                f"Stage {stage.name!r} produced a selection point and review is required.",
                stage=result.stage,
            )
        return CompileResult(result, (report, ), checkpoint)

    def _select_shape_bucket_segment(self, module: IRModule) -> IRModule:
        """Apply ``CompileOptions.shape_bucket_segment`` to the declaration."""

        index = self.options.shape_bucket_segment
        if index is None:
            return module
        declaration = shape_bucket_declaration(module)
        if declaration is None:
            raise StageError(
                "CompileOptions.shape_bucket_segment requires a module with a "
                "shape-bucket ('shape_bucket') metadata declaration.", stage=module.stage)
        segments = shape_bucket_segments(declaration)
        if index >= len(segments):
            raise StageError(
                f"shape_bucket_segment {index} is outside the declared range "
                f"0..{len(segments) - 1}.")
        binding = module.metadata.get("shape_bucket_binding")
        if binding is not None and int(binding["segment"]) != index:
            raise StageError(
                f"Module is already specialized to shape-bucket segment "
                f"{binding['segment']}; it cannot be re-specialized to {index}.",
                stage=module.stage)
        selected = {**dict(module.metadata["shape_bucket"]), "segment": index}
        return replace(module, metadata={**dict(module.metadata), "shape_bucket": selected})

    def compile(
        self, module: IRModule, *, stop_after: str | None = None,
        on_boundary: Callable[[IRModule], None] | None = None,
    ) -> CompileResult:
        verify_module(module)
        module = verify_module(self._bind_triton_tle_options(module))
        self._verify_bufferize_level(module)
        target = self._target_for_module(module)
        module = self._select_shape_bucket_segment(module)
        if module.stage == "packed" and self.options.shape_bucket_segment is not None:
            # This entry point has already passed the early specialization
            # stage. Bind the requested bucket before using the packed types.
            module = verify_module(bind_shape_buckets(module))
        # A terminal checkpoint bypasses Stage.run and its target verification.
        if module.stage == "bufferized_tir":
            saved = module.metadata.get("target")
            if saved in target_names() and getattr(get_target(saved), "verify_terminal_resume", False):
                if saved != self.target.name:
                    raise StageError(f"Final IR for {saved!r} cannot resume on {self.target.name!r}.", stage=module.stage)
            if getattr(self.target, "verify_terminal_resume", False):
                self.target.verify(module)
        if stop_after is not None:
            # An agent's misspelled boundary must not run the remaining
            # pipeline and freeze decisions it intended to edit.
            groups = {group.name: group.output_stage for group in PIPELINE_GROUPS}
            stop_after = groups.get(stop_after, stop_after)
            names = stage_names()
            valid = {module.stage, *names, *(get_stage(name).output_stage for name in names)}
            if stop_after not in valid:
                raise StageError(f"Unknown compiler stop boundary {stop_after!r}.", stage=module.stage)
        self.diagnostics.dumper.create_sub_dumper("Import").dump_module(
            module,
            "IRImport",
            category=DumpFlags.IMPORT_OPS,
        )
        reports: list[StageReport] = []
        current = module
        if self.c550.packed_q5k_header_words:
            from flagmega.passes.packed_linear_tile import plan_packed_q5k_header_words
            name = 'plan-packed-q5k-header-words'
            manager = PassManager(name)
            manager.add(FunctionalPass(name, plan_packed_q5k_header_words))
            started = time.perf_counter()
            outcome = manager.run(current)
            reports.append(self.diagnostics.record(name, current, outcome.module, started, dump_name=name,
                                                   pass_executions=outcome.executions))
            current = outcome.module
        if self.c550.packed_routed_q4k_header_words:
            from flagmega.passes.packed_linear_tile import plan_routed_q4k_header_words
            name = 'plan-routed-q4k-header-words'
            manager = PassManager(name)
            manager.add(FunctionalPass(name, plan_routed_q4k_header_words))
            started = time.perf_counter()
            outcome = manager.run(current)
            reports.append(self.diagnostics.record(name, current, outcome.module, started, dump_name=name,
                                                   pass_executions=outcome.executions))
            current = outcome.module
        if self.c550.packed_routed_iq4xs_header_words:
            from flagmega.passes.packed_linear_tile import plan_routed_iq4xs_header_words
            name = 'plan-routed-iq4xs-header-words'
            manager = PassManager(name)
            manager.add(FunctionalPass(name, plan_routed_iq4xs_header_words))
            started = time.perf_counter()
            outcome = manager.run(current)
            reports.append(self.diagnostics.record(name, current, outcome.module, started, dump_name=name,
                                                   pass_executions=outcome.executions))
            current = outcome.module
        if self.c550.packed_q8_scale_blocks:
            from flagmega.passes.packed_linear_tile import plan_packed_q8_scale_blocks
            name = 'plan-packed-q8-scale-blocks'
            manager = PassManager(name)
            manager.add(FunctionalPass(name, lambda value: plan_packed_q8_scale_blocks(
                value, two_rows=self.c550.packed_q8_two_rows)))
            started = time.perf_counter()
            outcome = manager.run(current)
            reports.append(self.diagnostics.record(name, current, outcome.module, started, dump_name=name,
                                                   pass_executions=outcome.executions))
            current = outcome.module
        if self.c550.metax_prepare_fuse:
            from dataclasses import replace
            if self.target.name != 'metax-c550':
                raise StageError('Fused preparation requires C550')
            current = replace(current, metadata={**current.metadata, 'metax_prepare_fuse': True})
        if self.c550.metax_compact_q8_cuda_round and not self.c550.metax_compact_q8_integer:
            raise StageError('CUDA-style Q8 rounding requires the integer Q8 candidate')
        if self.c550.metax_compact_q8_integer and not self.c550.metax_compact_q8:
            raise StageError('Integer Q8 blocks require compact Q8 activation')
        if self.c550.metax_compact_q8:
            if self.target.name != 'metax-c550':
                raise StageError('Compact Q8 activation requires C550')
            self.target.compact_q8 = True
            self.target.compact_q8_integer = self.c550.metax_compact_q8_integer
            self.target.compact_q8_cuda_round = self.c550.metax_compact_q8_cuda_round
        if self.c550.metax_gated_prepare:
            if self.target.name != 'metax-c550':
                raise StageError('Gated preparation requires C550')
            self.target.gated_prepare = True
        if self.c550.metax_dense_q8_pair:
            from dataclasses import replace
            if self.target.name != 'metax-c550':
                raise StageError('Dense Q8 pair requires C550')
            current = replace(current, metadata={**current.metadata, 'metax_dense_q8_pair': True})
        if self.c550.metax_routed_pair:
            from dataclasses import replace
            if self.target.name != 'metax-c550':
                raise StageError('Routed pair requires C550')
            current = replace(current, metadata={**current.metadata, 'metax_routed_pair': True})
        if self.c550.metax_soa_mma:
            if (self.target.name != 'metax-c550' or self.options.codegen_backend != 'triton-tle'
                    or not self.c550.metax_readonly_layout or not self.c550.metax_iq4_byteperm
                    or not self.c550.metax_compact_q8 or not self.c550.metax_compact_q8_integer):
                raise StageError('Selective SoA MMA requires C550 TLE, the sealed bitcode and compact readonly mode.')
            current = replace(current, metadata={**current.metadata, 'metax_soa_mma': True})
        feature_modes = ('metax_register_capped', 'metax_q8_virtual_pair', 'metax_q5_mtile', 'metax_independent_launches',
                         'metax_head_xpose', 'metax_dense_xpose', 'metax_grouped_xpose', 'metax_q8_xpose_pair',
                         'metax_wide_q5_xpose', 'metax_q5_bounded', 'metax_soa_panel16')
        head_count = self.c550.head_partials
        if head_count not in (416, 832, 1664):
            raise StageError('C550 persistent head requires 416, 832 or 1664 partials.')
        selected_features = {name: True for name in feature_modes if getattr(self.c550, name)}
        if selected_features or head_count != 416:
            if (self.target.name != 'metax-c550' or self.options.codegen_backend != 'triton-tle'
                    or not self.c550.metax_readonly_layout or not self.c550.metax_iq4_byteperm
                    or not self.c550.metax_compact_q8 or not self.c550.metax_compact_q8_integer):
                raise StageError('Register-capped kernel capabilities require compact C550 TLE readonly and sealed bitcode.')
            current = replace(current, metadata={**current.metadata, **selected_features,
                                                 'metax_head_partials': head_count})
        if self.c550.metax_soa_batch_pair:
            from dataclasses import replace
            if self.target.name != 'metax-c550' or not self.c550.metax_readonly_layout or self.options.codegen_backend != 'triton-tle':
                raise StageError('SoA batch pairing requires C550 triton-tle readonly layout.')
            current = replace(current, metadata={**current.metadata, 'metax_soa_batch_pair': True})
        if self.c550.metax_prepare_group4:
            from dataclasses import replace
            if self.target.name != 'metax-c550':
                raise StageError('Prepare group-4 requires C550')
            current = replace(current, metadata={**current.metadata, 'metax_prepare_group4': True})
        if self.c550.packed_q5_nibble_pairs:
            from dataclasses import replace
            if self.target.name != 'metax-c550':
                raise StageError('Packed Q5 nibble pairs require C550')
            current = replace(current, metadata={**current.metadata, 'packed_q5_nibble_pairs': True})
        if self.c550.metax_iq4_byteperm:
            from dataclasses import replace
            if self.target.name != 'metax-c550':
                raise StageError('IQ4_XS byte selection requires C550')
            current = replace(current, metadata={**current.metadata, 'metax_iq4_byteperm': True})
        if self.c550.packed_q4_nibble_pairs:
            from dataclasses import replace
            if self.target.name != 'metax-c550':
                raise StageError('Packed Q4 nibble pairs require C550')
            current = replace(current, metadata={**current.metadata, 'packed_q4_nibble_pairs': True})
        if self.c550.metax_rope_kv_write:
            from dataclasses import replace
            if self.target.name != 'metax-c550':
                raise StageError('RoPE KV fusion requires C550')
            current = replace(current, metadata={**current.metadata, 'metax_rope_kv_write': True})
        if self.c550.packed_q6_halfwords:
            from flagmega.passes.packed_linear_tile import plan_packed_q6_halfwords
            if self.target.name != 'metax-c550':
                raise StageError('Packed Q6 halfwords require C550')
            name = 'plan-packed-q6-halfwords'
            manager = PassManager(name)
            manager.add(FunctionalPass(name, plan_packed_q6_halfwords))
            started = time.perf_counter()
            outcome = manager.run(current)
            reports.append(self.diagnostics.record(name, current, outcome.module, started, dump_name=name,
                                                    pass_executions=outcome.executions))
            current = outcome.module
        if self.c550.packed_q6_tail_scale:
            from flagmega.passes.packed_linear_tile import plan_packed_q6_tail_scale
            name = 'plan-packed-q6-tail-scale'
            manager = PassManager(name)
            manager.add(FunctionalPass(name, plan_packed_q6_tail_scale))
            started = time.perf_counter()
            outcome = manager.run(current)
            reports.append(self.diagnostics.record(name, current, outcome.module, started, dump_name=name,
                                                   pass_executions=outcome.executions))
            current = outcome.module
        if self.c550.ordered_pool_walk:
            from flagmega.passes.ordered_pool_walk import plan
            if self.target.name != 'metax-c550':
                raise StageError('Ordered pool walk requires C550')
            name = 'plan-ordered-pool-walk'
            manager = PassManager(name)
            manager.add(FunctionalPass(name, plan))
            before = current
            start = time.perf_counter()
            outcome = manager.run(current)
            current = outcome.module
            reports.append(self.diagnostics.record(
                name, before, current, start, dump_name=name, pass_executions=outcome.executions
            ))
        if self.c550.packed_linear_row_tiles:
            from flagmega.passes.packed_linear_tile import plan_packed_linear_tiles
            name = 'plan-packed-linear-row-tiles'
            group = f'{self._pass_manager_index:02d}_{name}'
            self._pass_manager_index += 1
            manager = PassManager(group, dumper=self.diagnostics.create_pass_manager_dumper(group))
            manager.add(FunctionalPass(name, plan_packed_linear_tiles))
            start = time.perf_counter()
            opt = manager.run(current)
            reports.append(self.diagnostics.record(name, current, opt.module, start, dump_name=group,
                                                   pass_executions=opt.executions))
            current = opt.module
        if self.c550.fuse_native_bf16_inputs:
            from flagmega.passes.graph.quantized.fuse_native_bf16_input import fuse_native_bf16_input
            if module.stage != 'imported':
                raise StageError('Native BF16 fusion must be enabled before model lowering.',stage=module.stage)
            name = 'fuse-native-bf16-input'
            group_name = f'{self._pass_manager_index:02d}_{name}'
            self._pass_manager_index += 1
            manager = PassManager(group_name,dumper=self.diagnostics.create_pass_manager_dumper(group_name))
            manager.add(FunctionalPass(name,fuse_native_bf16_input))
            started = time.perf_counter()
            fused = manager.run(current)
            current = fused.module
            reports.append(self.diagnostics.record(name,module,current,started,dump_name=group_name,
                                                   pass_executions=fused.executions))
        if on_boundary is not None:
            on_boundary(current)
        # A trusted checkpoint may already be at the requested boundary.
        # Checking only after scheduling another pass consumes later stages
        # (including decisions/freeze) before an agent can edit the proposal.
        stop_stages = {stop_after}
        if stop_after in stage_names():
            stop_stages.add(get_stage(stop_after).output_stage)
        stopped = current.stage in stop_stages
        for group in PIPELINE_GROUPS:
            if stopped:
                break
            if current.stage not in group.active_stages:
                continue
            members = expand_pipeline_passes(group, target)
            # The static import path keeps its exact pass inventory: a module
            # that neither declares a bucket nor carries a symbolic dimension
            # has nothing to bind, so the specialization pass is not even
            # entered (and its dumps do not renumber existing passes).
            if (shape_bucket_declaration(current) is None
                    and not module_dimension_symbols(current)
                    and "bind-shape-buckets" not in stop_stages
                    and "shape_buckets_bound" not in stop_stages):
                members = tuple(
                    member for member in members
                    if member.stage != "bind-shape-buckets"
                )
            manager_name = f"{self._pass_manager_index:02d}_{group.name}"
            self._pass_manager_index += 1
            pass_manager = PassManager(
                manager_name,
                dumper=self.diagnostics.create_pass_manager_dumper(manager_name),
            )
            simulated_stage = current.stage
            review_stage: str | None = None
            for member in members:
                stage = get_stage(member.stage)
                if not stage.accepts(simulated_stage):
                    continue
                pass_manager.add(
                    FunctionalPass(
                        member.name,
                        lambda value, selected_stage=stage: selected_stage.run(
                            value, target, require_adapter_free=self.options.require_adapter_free),
                        # Only the proposal annotation pass preserves this graph.
                        # An intervening agent pass invalidates it by default;
                        # another compile/resume owns a fresh AnalysisManager.
                        preserves=frozenset({PROPOSAL_ANALYSIS})
                        if stage.name == "propose-distribution" else frozenset(),
                    ))
                simulated_stage = stage.output_stage
                if stage.output_stage in stop_stages:
                    stopped = True
                    break
                if stage.selection_point and self.options.require_review:
                    review_stage = stage.output_stage
                    break
            source = current
            started = time.perf_counter()
            pass_result = pass_manager.run(current, after_pass=on_boundary)
            current = pass_result.module
            if not stopped and review_stage is None and current.stage != group.output_stage:
                raise StageError(
                    f"Pass manager {group.name!r} expected output stage {group.output_stage!r}, "
                    f"got {current.stage!r}.",
                    stage=current.stage,
                )
            report = self.diagnostics.record(
                group.name,
                source,
                current,
                started,
                dump_name=manager_name,
                pass_executions=pass_result.executions,
            )
            reports.append(report)
            if review_stage is not None:
                raise ReviewRequired(
                    f"Pass manager {group.name!r} produced selection stage {review_stage!r} and review is required.",
                    stage=review_stage,
                )
            if stopped:
                break
        if not stopped and current.stage != "bufferized_tir":
            raise StageError(f"No nncase-shaped pipeline group accepts stage {current.stage!r}.")
        checkpoint = None
        if self.options.work_dir is not None:
            checkpoint = emit_module(current, self.options.work_dir / "final.py")
        return CompileResult(current, tuple(reports), checkpoint)

    def compile_checkpoint(
        self,
        input_path: str | Path,
        *,
        output: str | Path | None = None,
        stop_after: str | None = None,
    ) -> CompileResult:
        result = self.compile(load_module(input_path), stop_after=stop_after)
        checkpoint = result.checkpoint
        if output is not None:
            checkpoint = emit_module(result.module, output)
        return CompileResult(result.module, result.reports, checkpoint)
