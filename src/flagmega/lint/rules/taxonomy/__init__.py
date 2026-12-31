# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Taxonomy lint rule pack registration."""

from __future__ import annotations

from flagmega.lint.core.registry import LintRule, RuleRegistry
from flagmega.lint.rules.taxonomy.layout import (
    FILE_EXTENSION_AND_PARTIALS,
    MAX_FLAT_FILES,
    PLATFORM_PLACEMENT,
    run_file_extension_and_partials,
    run_max_flat_files,
    run_platform_placement,
)
from flagmega.lint.rules.taxonomy.naming import (
    DTYPE_VOCAB,
    NO_REDUNDANT_AFFIX,
    PLATFORM_VOCAB,
    TRANSFORM_VERB_PREFIX,
    run_dtype_vocab,
    run_no_redundant_affix,
    run_platform_vocab,
    run_transform_verb_prefix,
)

TAXONOMY_RULES: tuple[LintRule, ...] = (
    LintRule(PLATFORM_VOCAB, "taxonomy", run_platform_vocab),
    LintRule(PLATFORM_PLACEMENT, "taxonomy", run_platform_placement),
    LintRule(NO_REDUNDANT_AFFIX, "taxonomy", run_no_redundant_affix),
    LintRule(DTYPE_VOCAB, "taxonomy", run_dtype_vocab),
    LintRule(MAX_FLAT_FILES, "taxonomy", run_max_flat_files),
    LintRule(FILE_EXTENSION_AND_PARTIALS, "taxonomy", run_file_extension_and_partials),
    LintRule(TRANSFORM_VERB_PREFIX, "taxonomy", run_transform_verb_prefix),
)


def register_rules(registry: RuleRegistry) -> None:
    registry.register_many(TAXONOMY_RULES)


__all__ = ["TAXONOMY_RULES", "register_rules"]
