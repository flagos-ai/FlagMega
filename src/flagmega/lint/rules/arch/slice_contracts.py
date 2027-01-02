# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative subsystem boundary contracts consumed by ``arch/module-slice-boundaries``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SubsystemBoundaryContract:
    """Anti-rot architectural boundary contract for one top-level FlagMega subsystem.

    New subsystems opt in progressively by adding one declarative entry to
    ``SUBSYSTEM_CONTRACTS`` as their vertical slices and colocated tests land.
    """

    subsystem: str
    feature_slices: frozenset[str] = frozenset()
    forbidden_imports: Mapping[str, frozenset[str]] = field(default_factory=dict)
    bootstrap_exemptions: Mapping[str, frozenset[str]] = field(default_factory=dict)
    forbidden_tokens: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    forbidden_file_patterns: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    retired_compat_barrels: tuple[str, ...] = ()
    retired_flat_test_dirs: tuple[str, ...] = ()
    colocated_tests: bool = False


SUBSYSTEM_CONTRACTS: tuple[SubsystemBoundaryContract, ...] = (
    SubsystemBoundaryContract(
        subsystem="runtime",
        feature_slices=frozenset({"offload", "host_staged", "pipelines"}),
        forbidden_imports={
            "hal": frozenset({"programs", "entries", "memory", "states", "host_staged", "offload", "pipelines"}),
            "core": frozenset({"entries", "host_staged", "offload", "pipelines"}),
            "memory": frozenset({"entries", "programs", "states", "host_staged", "offload", "pipelines"}),
            "states": frozenset({"entries", "programs", "backends", "host_staged", "offload", "pipelines"}),
            "profiling": frozenset({"entries", "programs", "host_staged", "offload", "pipelines"}),
            "programs": frozenset({
                "entries", "host_staged", "offload", "pipelines",
                "flagmega.ir.schemas.states.speculative_verify",
            }),
            "entries": frozenset({"host_staged", "offload", "pipelines"}),
            "backends": frozenset({"host_staged", "offload", "pipelines"}),
        },
        bootstrap_exemptions={
            "runtime/core/registry.py": frozenset({"host_staged"}),
            "runtime/programs/extension.py": frozenset({"offload"}),
            "runtime/entries/entry_selection.py": frozenset({"host_staged", "offload"}),
            "runtime/backends/triton/runtime.py": frozenset({"offload"}),
        },
        forbidden_tokens={
            "runtime/hal": ("nn.gated_delta_net",),
            "runtime/programs": ("expert_bank", "nvfp4", "dflash2", "speculative_verify"),
            "runtime/core/loader.py": (
                "host_staged", "HostStaged", "VerifiedCppProgramBundle", "VerifiedMultiBucketPackage",
                "k230", "K230", "canaan", "Canaan",
            ),
        },
        forbidden_file_patterns={
            "runtime/hal": ("pipeline*.py",),
        },
        retired_compat_barrels=(
            "runtime/core/module.py",
            "runtime/backends/cpp/module.py",
        ),
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="serving",
        feature_slices=frozenset({"speculative", "providers"}),
        forbidden_imports={
            "core": frozenset({
                "engine", "backends", "registry", "lifecycle", "transport", "speculative", "providers",
            }),
            "engine": frozenset({"backends", "registry", "lifecycle", "transport", "speculative", "providers"}),
            "backends": frozenset({"registry", "lifecycle", "transport", "speculative", "providers"}),
            "registry": frozenset({"lifecycle", "transport", "speculative", "providers"}),
            "lifecycle": frozenset({"transport", "speculative", "providers"}),
            "transport": frozenset({"providers"}),
        },
        bootstrap_exemptions={
            "serving/core/providers.py": frozenset({"providers"}),
            "serving/core/speculative_registry.py": frozenset({"speculative"}),
        },
        forbidden_tokens={
            "serving/backends": ("dflash2", "hexagon_ggml", "arm_ggml"),
            "serving/engine": ("dflash2", "hexagon_ggml", "arm_ggml"),
            "serving/lifecycle": ("hexagon_ggml", "arm_ggml", "HexagonGgmlServerSession", "ArmGgmlSession"),
            "serving/registry/store.py": ("arm_ggml", "hexagon_ggml"),
            "serving/registry/publish.py": ("hexagon_ggml", "has_dflash2_verify"),
            "serving/registry/hub/download.py": ("hexagon_ggml", "arm_ggml"),
            "serving/transport/chat_cli.py": ("HexagonPipelineBackend",),
        },
        retired_compat_barrels=(
            "serving/hexagon_ggml.py",
            "serving/hexagon_backend.py",
            "serving/hardware.py",
            "serving/hub.py",
            "serving/backend.py",
            "serving/engine.py",
            "serving/manager.py",
            "serving/store.py",
        ),
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="lint",
        feature_slices=frozenset({
            "rules/arch", "rules/taxonomy", "rules/static", "rules/style", "rules/budgets",
        }),
        forbidden_imports={
            "core": frozenset({"rules", "cli"}),
            "rules/arch": frozenset({"rules/taxonomy", "rules/static", "rules/style", "rules/budgets", "cli"}),
            "rules/taxonomy": frozenset({"rules/arch", "rules/static", "rules/style", "rules/budgets", "cli"}),
            "rules/static": frozenset({"rules/arch", "rules/taxonomy", "rules/style", "rules/budgets", "cli"}),
            "rules/style": frozenset({"rules/arch", "rules/taxonomy", "rules/static", "rules/budgets", "cli"}),
            "rules/budgets": frozenset({"rules/arch", "rules/taxonomy", "rules/static", "rules/style", "cli"}),
            "cli": frozenset({"rules"}),
        },
        retired_compat_barrels=(
            "lint/anti_rot.py",
            "lint/architecture.py",
            "lint/budgets.py",
            "lint/cache.py",
            "lint/command.py",
            "lint/hygiene.py",
            "lint/layers.py",
            "lint/op_stubs.py",
            "lint/safety.py",
            "lint/slices.py",
            "lint/sources.py",
            "lint/static.py",
            "lint/style.py",
            "lint/taxonomy.py",
        ),
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="optimize",
        feature_slices=frozenset({"harness", "telemetry", "publishing", "gates", "workers", "workflow"}),
        forbidden_imports={
            "core": frozenset({
                "model", "telemetry", "publishing", "gates", "state", "workers", "workflow", "cli", "harness", "render",
            }),
            "render": frozenset({
                "core", "model", "telemetry", "publishing", "gates", "state", "workers", "workflow", "cli", "harness",
            }),
            "harness": frozenset({
                "model", "telemetry", "publishing", "gates", "state", "workers", "workflow", "cli", "render",
            }),
            "model": frozenset({"telemetry", "publishing", "gates", "state", "workers", "workflow", "cli", "harness"}),
            "telemetry": frozenset({"publishing", "gates", "state", "workers", "workflow", "cli", "harness"}),
            "publishing": frozenset({"gates", "state", "workers", "workflow", "cli", "harness"}),
            "gates": frozenset({"state", "workers", "workflow", "cli", "harness"}),
            "state": frozenset({"workers", "workflow", "cli", "harness"}),
            "workers": frozenset({"workflow", "cli", "harness"}),
            "workflow": frozenset({"cli", "harness"}),
        },
        forbidden_tokens={
            "optimize/core/lease.py": ("nvidia-smi", "npu-smi"),
            "optimize/telemetry/profile/backend.py": ("torch_npu", "get_cann_version", "ASCEND_WORK_PATH"),
            "optimize/telemetry/profile/runner.py": ("qwen4",),
        },
        retired_compat_barrels=(
            "optimize/artifacts.py",
            "optimize/brief.py",
            "optimize/cli.py",
            "optimize/clock.py",
            "optimize/errors.py",
            "optimize/evidence.py",
            "optimize/figures.py",
            "optimize/gates.py",
            "optimize/generalization_gate.py",
            "optimize/hook.py",
            "optimize/jobs.py",
            "optimize/kernel_trace.py",
            "optimize/profile.py",
            "optimize/resources.py",
            "optimize/stage_ir.py",
            "optimize/state.py",
            "optimize/task.py",
            "optimize/task_validation.py",
        ),
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="analyze",
        feature_slices=frozenset({"artifact", "ttgir", "cubin", "trace"}),
        forbidden_imports={
            "core": frozenset({"artifact", "ttgir", "cubin", "trace"}),
            "artifact": frozenset({"ttgir", "cubin", "trace"}),
            "ttgir": frozenset({"cubin", "trace"}),
            "cubin": frozenset({"ttgir", "trace"}),
            "trace": frozenset({"ttgir", "cubin"}),
        },
        forbidden_tokens={
            "analyze/core": ("cubin", "ttgir", "pdl_wait", "tma_bulk", "cuobjdump", "nvidia", "sm120"),
        },
        retired_compat_barrels=(
            "analyze/cubin.py",
            "analyze/diff.py",
            "analyze/engine.py",
            "analyze/fact_sources.py",
            "analyze/facts.py",
            "analyze/model.py",
            "analyze/report.py",
            "analyze/trace.py",
            "analyze/ttgir.py",
            "analyze/ttgir_evidence.py",
            "analyze/ttgir_parser.py",
            "analyze/packs/__init__.py",
        ),
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="artifacts",
        feature_slices=frozenset({"expert_bank", "host_staging", "speculative", "serve"}),
        forbidden_imports={
            "core": frozenset({"readonly", "package", "expert_bank", "host_staging", "speculative", "serve"}),
            "readonly": frozenset({"package", "expert_bank", "host_staging", "speculative", "serve"}),
            "expert_bank": frozenset({"readonly", "package", "host_staging", "speculative", "serve"}),
            "host_staging": frozenset({"readonly", "package", "expert_bank", "speculative", "serve"}),
            "speculative": frozenset({"readonly", "package", "expert_bank", "host_staging", "serve"}),
            "serve": frozenset({"package", "expert_bank", "speculative"}),
            "package": frozenset({"serve", "speculative"}),
        },
        forbidden_tokens={
            "artifacts/core": ("rdata.image", "cubin", "dflash2", "nvfp4", "ggml", "spacemit"),
            "artifacts/package/writer.py": ("k230", "K230", "canaan", "Canaan"),
            "artifacts/package/reader.py": ("k230", "K230", "canaan", "Canaan"),
            "artifacts/package/contracts.py": ("k230", "K230", "canaan", "Canaan"),
        },
        retired_compat_barrels=(
            "artifacts/host_q8_0.py",
            "artifacts/host_staging.py",
            "artifacts/manifest.py",
            "artifacts/materialized_source.py",
            "artifacts/module.py",
            "artifacts/multi_bucket.py",
            "artifacts/pack.py",
            "artifacts/program_sources.py",
            "artifacts/rdata.py",
            "artifacts/rdata_reader.py",
            "artifacts/rdata_writer.py",
            "artifacts/reader.py",
            "artifacts/relocate.py",
            "artifacts/serve_manifest.py",
            "artifacts/serve_package.py",
            "artifacts/source_layout.py",
            "artifacts/speculative.py",
            "artifacts/triton_source.py",
            "artifacts/verify.py",
            "artifacts/readonly_layout/__init__.py",
            "artifacts/metadata/ggml_wire.py",
            "artifacts/serve/ggml_wire.py",
            "artifacts/serving/ggml_manifest.py",
            "artifacts/sources/source_contract.py",
        ),
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="compiler",
        feature_slices=frozenset({"ops", "models", "targets"}),
        forbidden_imports={
            "core": frozenset({"ops", "models", "targets"}),
            "ops": frozenset({"models", "targets"}),
            "models": frozenset({"targets", "ops"}),
        },
        bootstrap_exemptions={
            "compiler/core/evaluator/providers/__init__.py": frozenset({"ops"}),
            "compiler/core/passes/distributed/policy.py": frozenset({"ops"}),
            "compiler/core/passes/core/macro_lowering.py": frozenset({"ops"}),
            "compiler/core/importer/core/model.py": frozenset({"models"}),
            "compiler/core/targets/base.py": frozenset({"targets"}),
            "compiler/core/targets/plugin.py": frozenset({"ops"}),
            "compiler/core/targets/geometry.py": frozenset({"targets"}),
            "compiler/core/codegen/triton/families/selection/__init__.py": frozenset({"ops"}),
            "compiler/core/codegen/triton/families/selection/loader.py": frozenset({"ops"}),
            "compiler/core/codegen/triton/families/selection/workspaces.py": frozenset({"ops"}),
            "compiler/core/codegen/triton/programs/call_render_registry.py": frozenset({"ops"}),
            "compiler/core/codegen/triton/templates.py": frozenset({"ops"}),
            "compiler/core/codegen/cpp/templates.py": frozenset({"ops"}),
            "compiler/core/codegen/cpp/template_index.py": frozenset({"ops"}),
            "compiler/core/codegen/cpp/template_data/sections.py": frozenset({"ops"}),
            "compiler/core/codegen/cpp/bindings.py": frozenset({"ops"}),
            "compiler/core/codegen/cpp/build_support/toolchain.py": frozenset({"ops"}),
        },
        forbidden_tokens={
            "compiler/core/passes/distributed/policy.py": (
                "nn.rms_norm", "nn.paged_attention", "nn.gated_delta_net", "nn.moe_route",
            ),
            "compiler/core/codegen/triton/lowering.py": ("_VECTORIZABLE_SEMANTIC_OPS",),
            "compiler/core/importer/core/model.py": (
                "LlamaForCausalLM", "Qwen3ForCausalLM", "Qwen4MoeForCausalLM",
                "Glm5NextForConditionalGeneration", "DFlash2DraftModel",
            ),
            "compiler/core/evaluator/providers/__init__.py": (
                "moe_primitives", "attention_rotary", "gated_delta_core",
            ),
            "compiler/core/codegen/categories.py": ("_PROGRAMMATIC_KERNEL_FAMILIES",),
            "compiler/core/codegen/backend_options.py": ("k230", "K230", "canaan", "Canaan"),
            "compiler/core/codegen/cpp/bindings.py": ("qkv_parallel_linear", "dense_matmul_glu"),
            "compiler/core/codegen/triton/cost_model.py": (
                "routed_bank_down", "routed_bank_gate_up", "gdn_recurrent",
                "staged_routing", "sparse_experts_gate_up", "dense_matmul_glu", "qkv_parallel_linear",
            ),
            "compiler/core/codegen/triton/families/legacy_workload.py": (
                "routed_bank_down", "routed_bank_gate_up", "dense_matmul_glu", "block_fp8",
            ),
            "compiler/core/codegen/triton/families/legacy_cost_estimates.py": (
                "routed_bank_down", "routed_bank_gate_up", "gdn_recurrent", "staged_routing",
            ),
            "compiler/core/codegen/triton/families/selection/core.py": ("gdn_convolution", "gdn_recurrent"),
            "compiler/core/codegen/triton/families/selection/dispatch.py": (
                "Q6_K", "q6_k", "prequantize_q8_1", "dp4a_q8", "paired_swiglu",
                "flash_tile_m", "conv_bm", "mma_tile_m", "gemv_tile_n",
                "math.matmul", "nn.matmul_glu", "nn.quantized_matmul",
            ),
            "compiler/core/codegen/triton/families/selection/loader.py": ("rotary_embedding", "qkv_parallel_linear"),
            "compiler/ops/fused/codegen/triton/select.py": (
                "routed_nvfp4_mlp", "paired_glu", "quantize_nvfp4", "quantize_q8_1", "conv_epilogue",
            ),
        },
        forbidden_file_patterns={
            "compiler/core/codegen/triton/kernels/_shared": (
                "*gdn*.py", "*moe*.py", "*sdpa*.py", "*gqa*.py", "*dflash*.py",
                "*hc8*.py", "*q6_k*.py", "*routed*.py", "*norm_q8*.py", "*verify_*.py",
                "*iq4_xs*.py", "*iq4_exact*.py", "*iq4_packed*.py", "*q5_*.py",
                "static_projection.py.jinja",
            ),
            "compiler/core/codegen/triton/kernels/_shared/ggml": ("*.py.jinja",),
            "compiler/ops/conv/codegen/triton/templates": ("*.py.jinja",),
            "compiler/ops/fused/codegen/triton/templates": ("*.py.jinja",),
            "compiler/ops/norm/codegen/triton/templates/norm_quantize_nvfp4": ("*.py.jinja",),
            "compiler/ops/attention/codegen/triton/templates/rotary_positions": ("*.py.jinja",),
            "compiler/ops/attention/codegen/triton/templates/rotary_embedding/platforms/nvidia": (
                "bounded_trig.py.jinja",
            ),
            "compiler/ops/attention/codegen/triton/templates/update_paged_attention_kv_cache/platforms/nvidia": (
                "pack_int8.py.jinja",
            ),
            "compiler/ops/attention/codegen/triton/templates/sdpa": ("portable.py.jinja",),
            "compiler/ops/recurrent/codegen/triton/templates/depthwise_state_convolution": ("*.py.jinja",),
            "compiler/ops/recurrent/codegen/triton/templates/ragged_gdn_convolution": ("*.py.jinja",),
            "compiler/ops/sampling/codegen/triton/templates/greedy_sample": ("_reduce.py.jinja",),
            "compiler/ops/matmul/codegen/triton/templates/dense_matmul": ("warp_gemv.py.jinja",),
        },
        retired_compat_barrels=(
            "compiler/core/codegen/triton/kernel_call_renderers.py",
            "compiler/core/codegen/triton/families/platforms/nvidia/sm120/decode.py",
            "compiler/driver.py",
            "compiler/options.py",
            "compiler/stages.py",
            "compiler/selection.py",
            "compiler/rules/__init__.py",
            "compiler/passes/__init__.py",
            "compiler/evaluator/__init__.py",
            "compiler/importer/__init__.py",
            "compiler/codegen/__init__.py",
            "compiler/pattern_match/__init__.py",
            "compiler/egraph/__init__.py",
            "compiler/diagnostics/__init__.py",
            "compiler/fusion/__init__.py",
            "compiler/targets/core/__init__.py",
        ),
        retired_flat_test_dirs=(
            "codegen",
            "passes",
            "importer",
            "targets",
            "rules",
            "evaluator",
            "pattern_match",
            "diagnostics",
        ),
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="abi",
        retired_compat_barrels=(
            "abi/platforms/canaan/k230/buffer_access.py",
            "abi/memory/buffer_access.py",
        ),
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="hosting",
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="query",
        colocated_tests=True,
    ),
    SubsystemBoundaryContract(
        subsystem="ir",
        forbidden_tokens={
            "ir/bufferization/accesses/invoke_accesses.py": (
                "k230",
                "K230",
                "canaan",
                "Canaan",
                "nn.gdn_convolution",
                "nn.gdn_recurrent_core",
            ),
        },
        colocated_tests=True,
    ),
)

__all__ = [
    "SUBSYSTEM_CONTRACTS",
    "SubsystemBoundaryContract",
]
