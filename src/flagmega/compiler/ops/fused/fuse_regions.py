# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse pure, single-consumer SSA chains using declarative hardware profiles and cost."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from math import prod

from flagmega.contracts.fusion_policy import (
    ALL_FUSION_PATTERNS,
    DEFAULT_FUSION_PATTERNS,
    FusionRule,
    FusionTuningTable,
    default_fusion_tuning_table,
)
from flagmega.contracts.hardware_model import HardwareModel
from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import IRModule, Node, TensorType, logical_type
from flagmega.ir.core.region import InlineRegion, Region
from flagmega.ir.core.verify import verify_module
from flagmega.ir.ops.core import get_definition
from flagmega.ir.types.quantized_type import QuantizedTensorType

_MATMUL = frozenset({"math.matmul", "nn.matmul"})
_NORM = frozenset({"nn.rms_norm", "nn.layer_norm"})
_ROPE = "nn.rotary_embedding"
_QUANTIZE = "tensors.quantize"
_EPILOGUE = frozenset({"math.add", "math.silu", "math.gelu", "math.sigmoid", "math.mul"})
_REWRITE_TO_PATTERN = {"rms_norm_rope": "norm_rope"}


@dataclass(frozen=True)
class FusionScore:
    """Analytical fusion benefit (microseconds) and resource-gate verdict."""

    feasible: bool
    reason: str = ""
    net_benefit_us: float = 0.0
    saved_bytes: int = 0
    traffic_saved_us: float = 0.0
    launch_saved_us: float = 0.0
    pressure_penalty_us: float = 0.0
    rule_action: str | None = None


def _upper_size(node: Node) -> int:
    t = logical_type(node.type)
    if not hasattr(t, "shape") or not hasattr(t, "dtype"):
        return 0
    shape = [dim.maximum for dim in t.shape]
    if any(size is None for size in shape):
        return 0
    return prod(shape) * t.dtype.itemsize


def _row_size(node: Node) -> int:
    t = logical_type(node.type)
    if not hasattr(t, "shape") or not hasattr(t, "dtype"):
        return 0
    shape = [dim.maximum for dim in t.shape]
    if not shape or shape[-1] is None:
        return 0
    return shape[-1] * t.dtype.itemsize


def _chain_dimensions(chain: tuple[Node, ...]) -> tuple[int, int]:
    t = logical_type(chain[-1].type)
    if not hasattr(t, "shape"):
        return 1, 1
    shape = [dim.maximum for dim in t.shape]
    if not shape or any(size is None for size in shape):
        return 1, 1
    if len(shape) == 1:
        return 1, max(1, shape[0])
    return max(1, prod(shape[:-1])), max(1, shape[-1])


def _live_captures(chain: tuple[Node, ...]) -> int:
    members = {node.id for node in chain}
    return len(dict.fromkeys(value for node in chain for value in node.inputs if value not in members))


def _chain_weight_encoding(chain: tuple[Node, ...]) -> str | None:
    for node in reversed(chain):
        if isinstance(node.type, QuantizedTensorType):
            return node.type.encoding.name
        encoding = node.attrs.get("encoding")
        if isinstance(encoding, str) and encoding:
            return encoding
    return None


@dataclass(frozen=True)
class FusionPolicy:
    patterns: frozenset[str] = DEFAULT_FUSION_PATTERNS
    minimum_savings_bytes: int = 1
    minimum_benefit_us: float = 0.0
    max_region_ops: int | None = None
    max_live_intermediates: int | None = None
    max_sram_fraction: float = 0.75
    rules: tuple[FusionRule, ...] = ()
    tuning: FusionTuningTable | None = None

    def __post_init__(self):
        object.__setattr__(self, "patterns", frozenset(self.patterns))
        object.__setattr__(self, "rules", tuple(self.rules))
        if not self.patterns <= ALL_FUSION_PATTERNS or self.minimum_savings_bytes < 0:
            raise ValueError("Invalid fusion patterns or savings threshold.")
        if self.minimum_benefit_us < 0:
            raise ValueError("minimum_benefit_us must be non-negative.")
        if self.max_region_ops is not None and self.max_region_ops < 2:
            raise ValueError("A fusion region needs at least two operations.")
        if self.max_live_intermediates is not None and self.max_live_intermediates < 1:
            raise ValueError("max_live_intermediates must be a positive integer.")
        if not 0 < self.max_sram_fraction <= 1.0:
            raise ValueError("max_sram_fraction must be in (0, 1].")

    @classmethod
    def from_hardware(
        cls, hardware: HardwareModel | None, *, tuning: FusionTuningTable | None = None,
    ) -> FusionPolicy:
        if hardware is None:
            return cls(tuning=tuning)
        profile = hardware.fusion
        blocked = {
            _REWRITE_TO_PATTERN[name]
            for name in hardware.disabled_graph_rewrites
            if name in _REWRITE_TO_PATTERN
        }
        return cls(
            patterns=profile.enabled_patterns - blocked,
            minimum_savings_bytes=profile.minimum_savings_bytes,
            minimum_benefit_us=profile.minimum_benefit_us,
            max_region_ops=profile.max_region_ops,
            max_live_intermediates=profile.max_live_intermediates,
            max_sram_fraction=profile.max_sram_fraction,
            rules=profile.rules,
            tuning=tuning,
        )

    def _matching_rule(
        self, pattern: str, chain: tuple[Node, ...], hardware: HardwareModel | None,
    ) -> FusionRule | None:
        target_name = hardware.target_name if hardware is not None else None
        dtype = getattr(logical_type(chain[0].type), "dtype", None)
        dtype_name = dtype.value if dtype is not None else None
        encoding = _chain_weight_encoding(chain)
        m, n = _chain_dimensions(chain)
        ops = len(chain)
        external_table = default_fusion_tuning_table() if self.tuning is None else self.tuning
        external = external_table.lookup(
            target_name, pattern=pattern, dtype=dtype_name, weight_encoding=encoding, m=m, n=n, ops=ops,
        )
        if external:
            return external[0]
        builtin_rules = self.rules or (hardware.fusion.rules if hardware is not None else ())
        if builtin_rules:
            builtin = FusionTuningTable(rules=builtin_rules).lookup(
                target_name, pattern=pattern, dtype=dtype_name, weight_encoding=encoding, m=m, n=n, ops=ops,
            )
            if builtin:
                return builtin[0]
        return None

    def evaluate(
        self, pattern: str, chain: tuple[Node, ...], hardware: HardwareModel | None,
    ) -> FusionScore:
        """Evaluate legality, SRAM/register budgets, and analytical fusion benefit."""
        rule = self._matching_rule(pattern, chain, hardware)
        action = rule.action if rule is not None else None
        if action == "forbid":
            return FusionScore(False, "Forbidden by declarative fusion rule.", rule_action=action)
        if pattern not in self.patterns and action != "prefer":
            return FusionScore(False, f"Fusion pattern {pattern!r} is disabled.", rule_action=action)
        if hardware is not None:
            output = chain[-1].type
            if isinstance(output, QuantizedTensorType) and output.encoding.name not in hardware.quant_encodings:
                return FusionScore(False, "Target does not support output quantization encoding.", rule_action=action)
        max_ops = (rule.max_region_ops if rule is not None and rule.max_region_ops is not None
                   else self.max_region_ops)
        if max_ops is not None and len(chain) > max_ops:
            return FusionScore(False, "Chain exceeds max_region_ops.", rule_action=action)
        live = _live_captures(chain)
        max_live = (rule.max_live_intermediates if rule is not None and rule.max_live_intermediates is not None
                    else self.max_live_intermediates)
        if max_live is not None and live > max_live and action != "prefer":
            return FusionScore(False, "Chain exceeds max_live_intermediates register budget.", rule_action=action)
        saved = 2 * sum(_upper_size(node) for node in chain[:-1])
        min_savings = (rule.min_savings_bytes if rule is not None and rule.min_savings_bytes is not None
                       else self.minimum_savings_bytes)
        if saved < min_savings and action != "prefer":
            return FusionScore(False, "Elided intermediate traffic below threshold.", saved_bytes=saved,
                               rule_action=action)
        if hardware is None:
            return FusionScore(True, net_benefit_us=float(saved), saved_bytes=saved, rule_action=action)
        if hardware.sram_capacity_bytes > 0 and any(node.op in _NORM | _MATMUL or node.op == _QUANTIZE
                                                    for node in chain):
            row_working_set = sum(_row_size(node) for node in chain[:-1])
            sram_limit = hardware.sram_capacity_bytes * self.max_sram_fraction
            if row_working_set > sram_limit and action != "prefer":
                return FusionScore(False, "Row working set exceeds on-chip SRAM fusion budget.",
                                   saved_bytes=saved, rule_action=action)
        bandwidth = hardware.hbm_bandwidth_gbps * hardware.calibration.bandwidth_efficiency
        launch = hardware.calibration.launch_overhead_us or 0.0
        traffic_us = saved / (bandwidth * 1000) if bandwidth else 0.0
        launch_us = launch * (len(chain) - 1)
        pressure_us = 0.15 * max(0, live - 4) * (launch or 0.5)
        net_us = traffic_us + launch_us - pressure_us
        min_benefit = (rule.min_benefit_us if rule is not None and rule.min_benefit_us is not None
                       else self.minimum_benefit_us)
        if action == "prefer":
            net_us = max(net_us, min_benefit + 1e-3) * 1.25
        if net_us <= 0 or net_us < min_benefit:
            return FusionScore(False, "Analytical net benefit is below threshold.",
                               net_benefit_us=net_us, saved_bytes=saved,
                               traffic_saved_us=traffic_us, launch_saved_us=launch_us,
                               pressure_penalty_us=pressure_us, rule_action=action)
        return FusionScore(True, net_benefit_us=net_us, saved_bytes=saved,
                           traffic_saved_us=traffic_us, launch_saved_us=launch_us,
                           pressure_penalty_us=pressure_us, rule_action=action)

    def benefit(self, pattern: str, chain: tuple[Node, ...], hardware: HardwareModel | None) -> float:
        """Return analytical net benefit (us when hardware is known, else saved bytes), or 0 if rejected."""
        score = self.evaluate(pattern, chain, hardware)
        return score.net_benefit_us if score.feasible else 0.0


def _eligible(node: Node) -> bool:
    return (
        node.effect.is_pure
        and node.metadata.get("execution_mesh") is None
        and node.attrs.get("compute_profile", "default") == "default"
        and not (node.op == "nn.layer_norm" and node.attrs.get("variance_mode") == "centered")
        and (
            isinstance(node.type, TensorType)
            or node.op == _QUANTIZE and isinstance(node.type, QuantizedTensorType)
        )
    )


def _pointwise(node: Node) -> bool:
    return node.op == "tensors.cast" or (
        node.op.startswith("math.") and get_definition(node.op).sharding_trait == "elementwise"
    )


def _pattern(chain: tuple[Node, ...], *, enabled: frozenset[str] = DEFAULT_FUSION_PATTERNS) -> str | None:
    ops = tuple(node.op for node in chain)
    if ops[0] in _MATMUL:
        tail = ops[1:-1] if ops[-1] == _QUANTIZE else ops[1:]
        tail = tail[:-1] if tail and tail[-1] == "nn.rms_norm" else tail
        if all(op in _EPILOGUE for op in tail):
            return "matmul_epilogue"
    if ops[-1] == _QUANTIZE and ops[-2] in _NORM and ops[:-2] in ((), ("math.add",)):
        return "norm_quant"
    if "norm_rope" in enabled and ops[-1] == _ROPE and ops[-2] == "nn.rms_norm" and ops[:-2] in ((), ("math.add",)):
        return "norm_rope"
    if "residual_norm" in enabled and ops == ("math.add", "nn.rms_norm") or (
        "residual_norm" in enabled and ops == ("math.add", "nn.layer_norm")
    ):
        return "residual_norm"
    if all(_pointwise(node) for node in chain):
        return "elementwise_chain"
    return None


def _scope_index(module: IRModule) -> dict[str, str | None]:
    # A graph may share nodes across functions. Only fuse within a single scope.
    owners = {}
    for function in module.functions:
        visited = set()
        pending = list(function.outputs)
        while pending:
            value = pending.pop()
            if value in visited:
                continue
            visited.add(value)
            if value in owners:
                owners[value] = None
            else:
                owners[value] = function.name
            pending.extend(module.node_map[value].inputs)
    return owners


def _make_region(chain: tuple[Node, ...], module: IRModule, *, pattern: str) -> Node:
    members = {node.id for node in chain}
    captures = tuple(dict.fromkeys(value for node in chain for value in node.inputs if value not in members))
    outer_args = tuple(module.node_map[value] for value in captures)
    args = tuple(Node(value.id, "builtin.var", (), value.type, attrs={"name": value.id}) for value in outer_args)
    root = chain[-1]
    region = InlineRegion(Region("body", captures, (root.id,)), (*args, *chain))
    attrs = {"region": region, "pattern": pattern}
    if "name" in root.attrs:
        attrs["name"] = root.attrs["name"]
    return make_node(root.id, "builtin.fused_region", outer_args, attrs=attrs, metadata=root.metadata)


def _choose_chains(module: IRModule, policy: FusionPolicy, hardware: HardwareModel | None):
    users = defaultdict(set)
    epochs = {}
    epoch = 0
    for node in module.nodes:
        epoch += not node.effect.is_pure
        epochs[node.id] = epoch
        for value in node.inputs:
            users[value].add(node.id)
    protected = {value for fn in module.functions for value in (*fn.parameters, *fn.outputs)}
    selected = {point.owner for point in module.selection_points}
    protected.update(selected)
    owners = _scope_index(module)
    covered = set()
    active_patterns = policy.patterns | {rule.pattern for rule in policy.rules if rule.action == "prefer"}
    for root in reversed(module.nodes):
        if root.id in covered or root.id in selected or owners.get(root.id) is None or not _eligible(root):
            continue
        best, best_pattern, benefit = (), "", 0.0
        pending = [((root,), {root.id})]
        while pending:
            chain, members = pending.pop()
            first = chain[0]
            if len(chain) > 1 and (pattern := _pattern(chain, enabled=active_patterns)) is not None and (
                pattern != "elementwise_chain" or all(len(users[node.id]) == 1 for node in chain[:-1])
            ):
                score = policy.benefit(pattern, chain, hardware)
                if score > benefit:
                    best, best_pattern, benefit = chain, pattern, score
            if (first.op in _MATMUL
                    or policy.max_region_ops is not None and len(chain) >= policy.max_region_ops):
                continue
            # Norm, RoPE, and quantization consume the chain through their value input.
            inputs = first.inputs[:1] if first.op in _NORM or first.op in {_QUANTIZE, _ROPE} else first.inputs
            for value in dict.fromkeys(inputs):
                if (value in protected or value in covered or not users[value] <= members
                        or owners.get(value) != owners[root.id] or epochs[value] != epochs[root.id]):
                    continue
                node = module.node_map[value]
                if _eligible(node) and (node.op in _MATMUL | _NORM or _pointwise(node)):
                    pending.append(((node, *chain), members | {value}))
        if best:
            covered.update(node.id for node in best)
            yield best, best_pattern


def fuse_regions(
    module: IRModule,
    hardware: HardwareModel | None = None,
    *,
    policy: FusionPolicy | None = None,
    tuning: FusionTuningTable | None = None,
) -> IRModule:
    """Form verified high-level regions. Keep root IDs and all external bindings."""
    if module.dialect != "high_level":
        raise ValueError("Fusion requires high-level IR.")
    verify_module(module)
    effective_policy = (
        policy if policy is not None
        else FusionPolicy.from_hardware(hardware, tuning=tuning) if hardware is not None
        else FusionPolicy(tuning=tuning)
    )
    replacements = {}
    removed = set()
    for chain, pattern in _choose_chains(module, effective_policy, hardware):
        replacements[chain[-1].id] = _make_region(chain, module, pattern=pattern)
        removed.update(node.id for node in chain[:-1])
    if not replacements:
        return module
    nodes = tuple(replacements.get(node.id, node) for node in module.nodes if node.id not in removed)
    return verify_module(replace(module, nodes=nodes))
