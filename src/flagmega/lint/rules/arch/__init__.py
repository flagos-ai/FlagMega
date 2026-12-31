# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Architecture lint rule pack registration."""

from __future__ import annotations

from flagmega.lint.core.registry import LintRule, RuleRegistry
from flagmega.lint.rules.arch.boundaries import (
    CROSS_BACKEND,
    MODEL_MAGIC,
    NO_TIR_FUSION,
    OPAQUE_ARTIFACTS,
    POST_CODEGEN_FUSION,
    RUNTIME_KERNELS,
    run_cross_backend,
    run_model_magic,
    run_no_tir_fusion,
    run_opaque_artifacts,
    run_post_codegen_fusion,
    run_runtime_kernels,
)
from flagmega.lint.rules.arch.generalization import GENERALIZATION_HYGIENE, run_generalization_hygiene
from flagmega.lint.rules.arch.hygiene import MODULE_HYGIENE, run_module_hygiene
from flagmega.lint.rules.arch.isolation import (
    FTT_BOUNDARY,
    NO_DIRECT_DRIVER_IN_MEMORY,
    PLUGIN_ISOLATION,
    RUNTIME_ISOLATION,
    run_ftt_boundary,
    run_no_direct_driver_in_memory,
    run_plugin_isolation,
    run_runtime_isolation,
)
from flagmega.lint.rules.arch.layers import LAYER_DAG, run_layer_dag
from flagmega.lint.rules.arch.purity import (
    ABI_CORE_PURITY,
    CORE_PURITY,
    PORTABLE_TEMPLATE_PURITY,
    SCHEDULE_CONFIG_PURITY,
    run_abi_core_purity,
    run_core_purity,
    run_portable_template_purity,
    run_schedule_config_purity,
)
from flagmega.lint.rules.arch.slices import MODULE_SLICE_BOUNDARIES, run_module_slice_boundaries

ARCH_RULES: tuple[LintRule, ...] = (
    LintRule(LAYER_DAG, "arch", run_layer_dag),
    LintRule(CORE_PURITY, "arch", run_core_purity),
    LintRule(PLUGIN_ISOLATION, "arch", run_plugin_isolation),
    LintRule(RUNTIME_ISOLATION, "arch", run_runtime_isolation),
    LintRule(MODULE_HYGIENE, "arch", run_module_hygiene),
    LintRule(RUNTIME_KERNELS, "arch", run_runtime_kernels, supports_ledger=True),
    LintRule(CROSS_BACKEND, "arch", run_cross_backend, supports_ledger=True),
    LintRule(MODEL_MAGIC, "arch", run_model_magic, supports_ledger=True),
    LintRule(OPAQUE_ARTIFACTS, "arch", run_opaque_artifacts, supports_ledger=True),
    LintRule(POST_CODEGEN_FUSION, "arch", run_post_codegen_fusion, supports_ledger=True),
    LintRule(NO_TIR_FUSION, "arch", run_no_tir_fusion, supports_ledger=True),
    LintRule(FTT_BOUNDARY, "arch", run_ftt_boundary, supports_ledger=True),
    LintRule(ABI_CORE_PURITY, "arch", run_abi_core_purity, supports_ledger=True),
    LintRule(PORTABLE_TEMPLATE_PURITY, "arch", run_portable_template_purity, supports_ledger=True),
    LintRule(SCHEDULE_CONFIG_PURITY, "arch", run_schedule_config_purity, supports_ledger=True),
    LintRule(NO_DIRECT_DRIVER_IN_MEMORY, "arch", run_no_direct_driver_in_memory, supports_ledger=True),
    LintRule(MODULE_SLICE_BOUNDARIES, "arch", run_module_slice_boundaries, supports_ledger=True),
    LintRule(GENERALIZATION_HYGIENE, "arch", run_generalization_hygiene),
)


def register_rules(registry: RuleRegistry) -> None:
    registry.register_many(ARCH_RULES)


__all__ = ["ARCH_RULES", "register_rules"]
