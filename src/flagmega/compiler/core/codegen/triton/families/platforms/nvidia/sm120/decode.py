# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native NVIDIA decode candidate registries."""


def sm120_selection_policy(workspace_annotator, *, ordinary, has_gqa):
    from flagmega.compiler.core.codegen.triton.selection import TritonTirSelectionPolicy

    return TritonTirSelectionPolicy(workspace_annotator)
