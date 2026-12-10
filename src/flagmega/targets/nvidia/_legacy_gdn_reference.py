# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Masked owner-row state prefetch profiles for recurrent GDN."""

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir import DType, RefType, T, TensorType, TupleType, VectorType, logical_type, tensor_type


R004_REFERENCE_ID = "tir.gdn_recurrent.r004_reference_v4"


def r004_reference_implementations():
    """Frozen C comparator; applicability requires the versioned standalone plan."""
    yield TritonImplementation(
        R004_REFERENCE_ID, "gdn_recurrent", "r004_reference_v4",
        {"tile_state": (128, 16), "projection_tile": 128,
         "phase_schema": "r004.gdn.column-register/v4"},
        {"standalone_module": "r004_C_full_p5_v4",
         "standalone_schema": "r004.gdn.standalone/v4"},
        facts={"internal_grid_barriers": 0},
    )

    yield TritonImplementation(
        "tir.gdn_recurrent.r004_column_v4", "gdn_recurrent", "r004_column_v4",
        {"tile_state": (128, 16), "projection_tile": 128, "phase_schema": "r004.gdn.column-register/v4"},
        {"standalone_module": "r004_T_full_p5_v4", "standalone_schema": "r004.gdn.standalone/v4"},
        facts={"internal_grid_barriers": 0},
    )

    yield TritonImplementation(
        "tir.gdn_recurrent.r004_column_v6", "gdn_recurrent", "r004_column_v6",
        {"tile_state": (128, 16), "projection_tile": 128, "phase_schema": "r004.gdn.column-register/v6"},
        {"standalone_module": "r004_T_full_p5_v6", "standalone_schema": "r004.gdn.standalone/v4"},
        facts={"internal_grid_barriers": 0},
    )

    yield TritonImplementation('tir.gdn_recurrent.r017_w1', 'gdn_recurrent', 'r017_w1',
        {'tile_state':(128,16), 'projection_tile':128, 'projection_window':1, 'phase_schema':'r017.gdn.ordered-window/v1'},
        {'standalone_module':'r017_T_full_p5_w1', 'standalone_schema':'r004.gdn.standalone/v4'},
        facts={'internal_grid_barriers':0})
    yield TritonImplementation('tir.gdn_recurrent.r017_w2', 'gdn_recurrent', 'r017_w2',
        {'tile_state':(128,16), 'projection_tile':128, 'projection_window':2, 'phase_schema':'r017.gdn.ordered-window/v1'},
        {'standalone_module':'r017_T_full_p5_w2', 'standalone_schema':'r004.gdn.standalone/v4'},
        facts={'internal_grid_barriers':0})
    yield TritonImplementation('tir.gdn_recurrent.r017_w4', 'gdn_recurrent', 'r017_w4',
        {'tile_state':(128,16), 'projection_tile':128, 'projection_window':4, 'phase_schema':'r017.gdn.ordered-window/v1'},
        {'standalone_module':'r017_T_full_p5_w4', 'standalone_schema':'r004.gdn.standalone/v4'},
        facts={'internal_grid_barriers':0})
    yield TritonImplementation('tir.gdn_recurrent.r017_w8', 'gdn_recurrent', 'r017_w8',
        {'tile_state':(128,16), 'projection_tile':128, 'projection_window':8, 'phase_schema':'r017.gdn.ordered-window/v1'},
        {'standalone_module':'r017_T_full_p5_w8', 'standalone_schema':'r004.gdn.standalone/v4'},
        facts={'internal_grid_barriers':0})
    yield TritonImplementation('tir.gdn_recurrent.r017_w16', 'gdn_recurrent', 'r017_w16',
        {'tile_state':(128,16), 'projection_tile':128, 'projection_window':16, 'phase_schema':'r017.gdn.ordered-window/v1'},
        {'standalone_module':'r017_T_full_p5_w16', 'standalone_schema':'r004.gdn.standalone/v4'},
        facts={'internal_grid_barriers':0})
    yield TritonImplementation('tir.gdn_recurrent.r017_w32', 'gdn_recurrent', 'r017_w32',
        {'tile_state':(128,16), 'projection_tile':128, 'projection_window':32, 'phase_schema':'r017.gdn.ordered-window/v1'},
        {'standalone_module':'r017_T_full_p5_w32', 'standalone_schema':'r004.gdn.standalone/v4'},
        facts={'internal_grid_barriers':0})
    yield TritonImplementation('tir.gdn_recurrent.r017_w64', 'gdn_recurrent', 'r017_w64',
        {'tile_state':(128,16), 'projection_tile':128, 'projection_window':64, 'phase_schema':'r017.gdn.ordered-window/v1'},
        {'standalone_module':'r017_T_full_p5_w64', 'standalone_schema':'r004.gdn.standalone/v4'},
        facts={'internal_grid_barriers':0})

    yield TritonImplementation('tir.gdn_recurrent.r017_split','gdn_recurrent','r017_split',
        {'tile_state':(128,16),'projection_tile':128,'phase_schema':'r017.gdn.split-ordered/v1'},
        {'standalone_module':'r017_T_full_p5_split','standalone_schema':'r004.gdn.standalone/v4'},
        facts={'internal_grid_barriers':0})

    yield TritonImplementation('tir.gdn_recurrent.r017_split4','gdn_recurrent','r017_split4',
        {'tile_state':(128,16),'projection_tile':128,'phase_schema':'r017.gdn.split-ordered/v1'},
        {'standalone_module':'r017_T_full_p5_split4','standalone_schema':'r004.gdn.standalone/v4'},
        facts={'internal_grid_barriers':0})
    yield TritonImplementation('tir.gdn_recurrent.r017_split8','gdn_recurrent','r017_split8',
        {'tile_state':(128,16),'projection_tile':128,'phase_schema':'r017.gdn.split-ordered/v1'},
        {'standalone_module':'r017_T_full_p5_split8','standalone_schema':'r004.gdn.standalone/v4'},
        facts={'internal_grid_barriers':0})

    yield TritonImplementation('tir.gdn_recurrent.r017_split4lut','gdn_recurrent','r017_split4lut',
        {'tile_state':(128,16),'projection_tile':128,'phase_schema':'r017.gdn.split-ordered/v1'},
        {'standalone_module':'r017_T_full_p5_split4lut','standalone_schema':'r004.gdn.standalone/v4'},
        facts={'internal_grid_barriers':0})

def r004_reference_applicable(node, context, implementation):
    """Fail closed: no default model, unvalidated plan, or other implementation."""
    from collections.abc import Mapping
    from flagmega.rules.ntt.r004_gdn_phase_bindings import (
        standalone_request, validate_phase_plan,
    )

    request = standalone_request(context.module)
    plan = node.attrs.get("phase_plan")
    if not (
        implementation.id == R004_REFERENCE_ID
        and node.op == "nn.gdn_recurrent_core"
        and isinstance(request, Mapping)
        and request.get("schema") == "r004.gdn.standalone/v4"
        and request.get("module") == "r004_C_full_p5_v4"
        and type(request.get("readonly_layer")) is int
        and 0 <= request["readonly_layer"] < 48
        and isinstance(plan, Mapping)
    ):
        return False
    validate_phase_plan(plan)
    return True


LEGACY_EXPORTS = ("r004_reference_implementations", "r004_reference_applicable", "R004_REFERENCE_ID")
