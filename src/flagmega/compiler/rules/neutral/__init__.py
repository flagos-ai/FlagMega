# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-independent semantic rewrite rules."""

from flagmega.compiler.rules.neutral.algebraic.fold_bitcast_bitcast import fold_bitcast_bitcast_rule
from flagmega.compiler.rules.neutral.algebraic.fold_cast import fold_cast_rule
from flagmega.compiler.rules.neutral.algebraic.fold_get_item_tuple import fold_get_item_tuple_rule
from flagmega.compiler.rules.neutral.algebraic.fuse_pre_post_ops import pre_post_ops_rules

__all__ = ["fold_bitcast_bitcast_rule", "fold_cast_rule", "fold_get_item_tuple_rule", "pre_post_ops_rules"]
