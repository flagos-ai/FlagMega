# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyFTT target facade for the Hexagon v73 (QCS9075, QCS8550) cDSP."""

from flagmega.compiler.core.targets.base import register_builtin_target
from flagmega.compiler.targets.hexagon import HEXAGON_V73, HexagonTarget


@register_builtin_target
class HexagonV73Target(HexagonTarget):
    name = "hexagon-v73"
    policy_version = "pyftt-hexagon-v73/v1"
    default_capability = HEXAGON_V73


__all__ = ["HexagonV73Target"]
