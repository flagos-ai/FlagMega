# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse pure, single-consumer SSA chains without changing arithmetic."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from math import prod

from flagmega.contracts.hardware_model import HardwareModel
from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import IRModule, Node, TensorType
from flagmega.ir.core.region import InlineRegion, Region
from flagmega.ir.core.verify import verify_module
from flagmega.ir.ops.core import get_definition
from flagmega.ir.types.quantized_type import QuantizedTensorType

_MATMUL = frozenset({"math.matmul", "nn.matmul"})
_NORM = frozenset({"nn.rms_norm", "nn.layer_norm"})
_QUANTIZE = "tensors.quantize"
_EPILOGUE = frozenset({"math.add", "math.silu", "math.gelu", "math.sigmoid", "math.mul"})
_PATTERNS = frozenset({"matmul_epilogue", "norm_quant", "elementwise_chain"})


@dataclass(frozen=True)
class FusionPolicy:
    patterns: frozenset[str] = _PATTERNS
    minimum_savings_bytes: int = 1
    max_region_ops: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "patterns", frozenset(self.patterns))
        if not self.patterns <= _PATTERNS or self.minimum_savings_bytes < 0:
            raise ValueError("Invalid fusion patterns or savings threshold.")
        if self.max_region_ops is not None and self.max_region_ops < 2:
            raise ValueError("A fusion region needs at least two operations.")

    def benefit(self, pattern: str, chain: tuple[Node, ...], hardware: HardwareModel | None) -> float:
        """Use elided materialization and calibrated launches as the fusion benefit."""
        if pattern not in self.patterns:
            return 0
        saved = 2 * sum(_upper_size(node) for node in chain[:-1])
        if saved < self.minimum_savings_bytes:
            return 0
        if hardware is None:
            return saved
        output = chain[-1].type
        if isinstance(output, QuantizedTensorType) and output.encoding.name not in hardware.quant_encodings:
            return 0
        bandwidth = hardware.hbm_bandwidth_gbps * hardware.calibration.bandwidth_efficiency
        launch = hardware.calibration.launch_overhead_us or 0
        return (saved / (bandwidth * 1000) if bandwidth else 0) + launch * (len(chain) - 1)


def _upper_size(node: Node) -> int:
    shape = [dim.maximum for dim in node.type.shape]
    if any(size is None for size in shape):
        return 0
    return prod(shape) * node.type.dtype.itemsize


def _eligible(node: Node) -> bool:
    return (
        node.effect.is_pure
        and node.metadata.get("execution_mesh") is None
        and node.attrs.get("compute_profile", "default") == "default"
        and (
            isinstance(node.type, TensorType)
            or node.op == _QUANTIZE and isinstance(node.type, QuantizedTensorType)
        )
    )


def _pointwise(node: Node) -> bool:
    return node.op == "tensors.cast" or (
        node.op.startswith("math.") and get_definition(node.op).sharding_trait == "elementwise"
    )


def _pattern(chain: tuple[Node, ...]) -> str | None:
    ops = tuple(node.op for node in chain)
    if ops[0] in _MATMUL:
        tail = ops[1:-1] if ops[-1] == _QUANTIZE else ops[1:]
        tail = tail[:-1] if tail and tail[-1] == "nn.rms_norm" else tail
        if all(op in _EPILOGUE for op in tail):
            return "matmul_epilogue"
    if ops[-1] == _QUANTIZE and ops[-2] in _NORM and ops[:-2] in ((), ("math.add",)):
        return "norm_quant"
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


def _make_region(chain: tuple[Node, ...], module: IRModule) -> Node:
    members = {node.id for node in chain}
    captures = tuple(dict.fromkeys(value for node in chain for value in node.inputs if value not in members))
    outer_args = tuple(module.node_map[value] for value in captures)
    args = tuple(Node(value.id, "builtin.var", (), value.type, attrs={"name": value.id}) for value in outer_args)
    root = chain[-1]
    region = InlineRegion(Region("body", captures, (root.id,)), (*args, *chain))
    attrs = {"region": region, "pattern": _pattern(chain)}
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
    for root in reversed(module.nodes):
        if root.id in covered or root.id in selected or owners.get(root.id) is None or not _eligible(root):
            continue
        best, benefit = (), 0
        pending = [((root,), {root.id})]
        while pending:
            chain, members = pending.pop()
            first = chain[0]
            if len(chain) > 1 and (pattern := _pattern(chain)) is not None and (
                pattern != "elementwise_chain" or all(len(users[node.id]) == 1 for node in chain[:-1])
            ):
                score = policy.benefit(pattern, chain, hardware)
                if score > benefit:
                    best, benefit = chain, score
            if (first.op in _MATMUL
                    or policy.max_region_ops is not None and len(chain) >= policy.max_region_ops):
                continue
            # Norm and quantization consume the chain through their value input.
            inputs = first.inputs[:1] if first.op in _NORM or first.op == _QUANTIZE else first.inputs
            for value in dict.fromkeys(inputs):
                if (value in protected or value in covered or not users[value] <= members
                        or owners.get(value) != owners[root.id] or epochs[value] != epochs[root.id]):
                    continue
                node = module.node_map[value]
                if _eligible(node) and (node.op in _MATMUL | _NORM or _pointwise(node)):
                    pending.append(((node, *chain), members | {value}))
        if best:
            covered.update(node.id for node in best)
            yield best


def fuse_regions(
    module: IRModule, hardware: HardwareModel | None = None, *, policy: FusionPolicy | None = None,
) -> IRModule:
    """Form verified high-level regions. Keep root IDs and all external bindings."""
    if module.dialect != "high_level":
        raise ValueError("Fusion requires high-level IR.")
    verify_module(module)
    replacements = {}
    removed = set()
    for chain in _choose_chains(module, policy or FusionPolicy(), hardware):
        replacements[chain[-1].id] = _make_region(chain, module)
        removed.update(node.id for node in chain[:-1])
    if not replacements:
        return module
    nodes = tuple(replacements.get(node.id, node) for node in module.nodes if node.id not in removed)
    return verify_module(replace(module, nodes=nodes))
