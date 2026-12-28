# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""E-graph fusion rewrite rules and hardware-calibrated NodeCost for builtin.fused_region."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Mapping
from math import prod

from flagmega.compiler.rules import RewriteResult, RewriteRule
from flagmega.compiler.rules.neutral.fusion.fuse_gated_blocks import (
    _match_gated_residual_add,
    _match_paired_glu,
    _match_swiglu,
)
from flagmega.compiler.rules.neutral.fusion.fuse_structured_regions import (
    _match_cast_rms_norm_cast,
    _match_conv_epilogue,
    _match_norm_epilogue,
    _match_norm_rope,
)
from flagmega.contracts.fusion_policy import (
    ALL_FUSION_PATTERNS,
    FusionTuningTable,
    default_fusion_tuning_table,
)
from flagmega.contracts.hardware_model import HardwareModel
from flagmega.ir.core.model import IRModule, Node, TensorType, TupleType, logical_type


def _tensor_bytes(ir_type) -> int:
    t = logical_type(ir_type)
    if isinstance(t, TupleType):
        return sum(_tensor_bytes(f) for f in t.fields)
    if not isinstance(t, TensorType):
        return 0
    extents = [d.maximum for d in t.shape]
    if any(e is None for e in extents):
        return 0
    return prod(extents) * t.dtype.itemsize


def _hardware_bw_and_launch(hardware: HardwareModel | None) -> tuple[float, float]:
    if hardware is None:
        return 1000.0, 5.0
    bw = max(1.0, hardware.hbm_bandwidth_gbps * hardware.calibration.bandwidth_efficiency)
    launch = hardware.calibration.launch_overhead_us or 5.0
    return bw, launch


def fusion_node_cost(
    hardware: HardwareModel | None = None,
    *,
    tuning: FusionTuningTable | None = None,
) -> Callable[[Node, IRModule], float]:
    """Hardware-calibrated E-graph NodeCost pricing primitives vs explicit builtin.fused_region."""
    bw_gbps, launch_us = _hardware_bw_and_launch(hardware)
    table = default_fusion_tuning_table() if tuning is None else tuning
    target_name = hardware.target_name if hardware is not None else None
    builtin_table = (
        FusionTuningTable(rules=hardware.fusion.rules)
        if hardware is not None and hardware.fusion.rules
        else None
    )

    def _cost(node: Node, module: IRModule) -> float:
        if node.op.startswith("builtin.") and node.op != "builtin.fused_region":
            return 0.0
        if node.op in ("tensors.quantize", "tensors.reshape"):
            return 0.0
        in_bytes = sum(_tensor_bytes(module.node_map[i].type) for i in node.inputs if i in module.node_map)
        out_bytes = _tensor_bytes(node.type)
        base_us = (in_bytes + out_bytes) / (bw_gbps * 1000.0) + launch_us
        if node.op != "builtin.fused_region":
            return base_us
        pattern = str(node.attrs.get("pattern", "custom_dag"))
        hint = node.attrs.get("schedule_hint") or {}
        weight_enc = hint.get("weight_encoding") if isinstance(hint, Mapping) else None
        out_t = logical_type(node.type)
        if isinstance(out_t, TupleType):
            out_t = logical_type(out_t.fields[0])
        shape = [d.maximum for d in out_t.shape] if isinstance(out_t, TensorType) else [1]
        m = prod(shape[:-1]) if len(shape) > 1 and all(v is not None for v in shape[:-1]) else 1
        n = shape[-1] if shape and shape[-1] is not None else 1
        dtype_name = out_t.dtype.value if isinstance(out_t, TensorType) else None
        ops = sum(1 for child in node.attrs["region"].nodes if child.op != "builtin.var")
        matched = table.lookup(
            target_name, pattern=pattern, dtype=dtype_name, weight_encoding=weight_enc, m=m, n=n, ops=ops,
        )
        if not matched and builtin_table is not None:
            matched = builtin_table.lookup(
                target_name, pattern=pattern, dtype=dtype_name, weight_encoding=weight_enc, m=m, n=n, ops=ops,
            )
        rule = matched[0] if matched else None
        if rule is not None and rule.action == "forbid":
            return base_us * 1000.0 + 1e6
        if hardware is not None and pattern not in hardware.fusion.enabled_patterns and (
            rule is None or rule.action != "prefer"
        ):
            return base_us * 1000.0 + 1e6
        live = len(node.inputs)
        pressure_us = 0.15 * max(0, live - 4) * (launch_us or 0.5)
        cost_us = base_us + pressure_us
        if rule is not None and rule.action == "prefer":
            cost_us *= 0.85
        return cost_us

    return _cost


def egraph_fusion_rules(
    *,
    patterns: Collection[str] | None = None,
) -> tuple[RewriteRule, ...]:
    """Return E-graph RewriteRules that introduce verified builtin.fused_region alternatives."""
    allowed = ALL_FUSION_PATTERNS if patterns is None else frozenset(patterns)
    specs = (
        ("FuseConvEpilogue", "math.add", "conv_epilogue", _match_conv_epilogue),
        ("FuseCastRmsNormCast", "tensors.cast", "norm_epilogue", _match_cast_rms_norm_cast),
        ("FuseNormEpilogue", "math.silu", "norm_epilogue", _match_norm_epilogue),
        ("FuseNormRope", "nn.rope", "norm_rope", _match_norm_rope),
        ("FuseSwiGLU", "math.mul", "elementwise_chain", _match_swiglu),
        ("FusePairedGLU", "math.mul", "matmul_epilogue", _match_paired_glu),
        ("FuseGatedResidualAdd", "math.add", "elementwise_chain", _match_gated_residual_add),
    )

    def _make_rule(name: str, root_op: str, matcher):
        def _apply(node: Node, module: IRModule):
            uses = Counter(inp for n in module.nodes for inp in n.inputs)
            protected = {out for fn in module.functions for out in fn.outputs}
            matched = matcher(node, module.node_map, uses, protected)
            if matched is None:
                return None
            return RewriteResult(matched[0])

        return RewriteRule(
            name, lambda node, _: node.op == root_op and node.effect.is_pure, _apply, root_ops=(root_op,),
        )

    return tuple(_make_rule(name, root_op, matcher) for name, root_op, pat, matcher in specs if pat in allowed)


__all__ = ["egraph_fusion_rules", "fusion_node_cost"]
