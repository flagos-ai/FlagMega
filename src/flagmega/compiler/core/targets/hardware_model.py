# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantitative, declarative target profiles for compiler cost models."""

from __future__ import annotations

from functools import cache
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from flagmega.contracts.fusion_policy import FusionProfile as FusionProfile
from flagmega.contracts.fusion_policy import FusionRule as FusionRule
from flagmega.contracts.hardware_model import (
    CatalogConfig as CatalogConfig,
)
from flagmega.contracts.hardware_model import (
    ComputeUnitSpec as ComputeUnitSpec,
)
from flagmega.contracts.hardware_model import (
    CostCalibration as CostCalibration,
)
from flagmega.contracts.hardware_model import (
    HardwareModel as HardwareModel,
)
from flagmega.contracts.hardware_model import (
    KernelImplementationSpec as KernelImplementationSpec,
)
from flagmega.contracts.hardware_model import (
    MemoryTierSpec as MemoryTierSpec,
)
from flagmega.contracts.hardware_model import (
    PolicyThresholds as PolicyThresholds,
)
from flagmega.contracts.schedule_tuning import ScheduleTuningRule, register_schedule_rules

_SPEC_ROOT = Path(__file__).resolve().parents[2] / "targets"
_TARGET_ALIASES = {"ascend-910": "ascend/c220", "iluvatar-bi-v150": "iluvatar/bi_v150"}
_DICT_SECTIONS = ("compute", "calibration", "fusion", "policy_thresholds", "catalog")
_LIST_UNION_SECTIONS = ("features", "quant_encodings", "disabled_graph_rewrites", "sources")
_RULE_SECTIONS = ("schedule_rules", "fusion_rules", "implementations")


def _merge_toml_docs(base: dict, child: dict) -> dict:
    merged = dict(base)
    for key, value in child.items():
        if key in _DICT_SECTIONS and isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = {**merged[key], **value}
        elif key in _RULE_SECTIONS and isinstance(merged.get(key), list) and isinstance(value, list):
            # Child rules precede inherited rules so target-specific overrides win ties.
            merged[key] = [*value, *merged[key]]
        elif key in _LIST_UNION_SECTIONS and isinstance(merged.get(key), list) and isinstance(value, list):
            merged[key] = list(dict.fromkeys((*merged[key], *value)))
        else:
            merged[key] = value
    return merged


def _op_platform_fragments(resolved: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Collect op-owned implementations, schedule_rules, and fusion_rules for a target TOML."""
    if len(resolved.parts) < 4 or resolved.parent.parent.name != "targets":
        return [], [], []
    compiler_dir = resolved.parent.parent.parent
    ops_root = compiler_dir / "ops"
    if not ops_root.is_dir():
        return [], [], []
    vendor, arch = resolved.parent.name, resolved.stem
    impls: list[dict] = []
    rules: list[dict] = []
    fusions: list[dict] = []
    for domain in sorted(ops_root.iterdir(), key=lambda p: p.name):
        if not domain.is_dir() or domain.name.startswith((".", "_")):
            continue
        fragment_path = domain / "codegen" / "platforms" / vendor / f"{arch}.toml"
        if not fragment_path.is_file():
            continue
        with fragment_path.open("rb") as source:
            fragment = tomllib.load(source)
        impls.extend(fragment.get("implementations", ()))
        rules.extend(fragment.get("schedule_rules", ()))
        fusions.extend(fragment.get("fusion_rules", ()))
    return impls, rules, fusions


def load_toml_document(path: Path, *, _seen: frozenset[Path] = frozenset()) -> dict:
    """Load a hardware TOML document, recursively resolving `extends` and op-platform overlays."""
    resolved = path.resolve()
    if resolved in _seen:
        raise ValueError(f"Cyclic TOML extends detected at {path}.")
    with resolved.open("rb") as source:
        data = tomllib.load(source)
    op_impls, op_rules, op_fusions = _op_platform_fragments(resolved)
    if op_impls:
        data["implementations"] = [*data.get("implementations", ()), *op_impls]
    if op_rules:
        data["schedule_rules"] = [*data.get("schedule_rules", ()), *op_rules]
    if op_fusions:
        data["fusion_rules"] = [*data.get("fusion_rules", ()), *op_fusions]
    extends = data.pop("extends", None)
    if extends is None:
        return data
    parents = (extends,) if isinstance(extends, str) else tuple(extends)
    if not all(isinstance(item, str) and item for item in parents):
        raise ValueError(f"Invalid extends entry in {path}: expected relative path string or list of strings.")
    merged: dict = {}
    seen = _seen | {resolved}
    for rel in parents:
        parent_doc = load_toml_document(resolved.parent / rel, _seen=seen)
        merged = _merge_toml_docs(merged, parent_doc)
    return _merge_toml_docs(merged, data)


def load_hardware_model(path_or_name: str | Path) -> HardwareModel:
    """Read a custom TOML path or a bundled target name."""
    path = Path(path_or_name)
    if isinstance(path_or_name, Path) or path.suffix == ".toml":
        # Custom specs can be edited and loaded again in the same process.
        return _load(path)
    name = _TARGET_ALIASES.get(path_or_name, path_or_name.replace("-", "/", 1))
    parts = name.split("/")
    if len(parts) != 2 or any(not part.replace("_", "").isalnum() for part in parts):
        raise ValueError(f"Unknown hardware target {path_or_name!r}.")
    return _load_builtin(name)


@cache
def _load_builtin(name: str) -> HardwareModel:
    model = _load((_SPEC_ROOT / name).with_suffix(".toml"))
    register_schedule_rules(model.target_name, model.schedule_rules)
    return model


def _load(path: Path) -> HardwareModel:
    data = load_toml_document(path)
    try:
        raw_rules = data.pop("schedule_rules", ())
        raw_fusion_rules = data.pop("fusion_rules", ())
        raw_implementations = data.pop("implementations", ())
        raw_catalog = dict(data.pop("catalog", {}))
        raw_fusion = dict(data.pop("fusion", {}))
        raw_thresholds = dict(data.pop("policy_thresholds", {}))
        target_name = data["target_name"]
        schedule_rules = tuple(
            ScheduleTuningRule.from_data({"target": target_name, **rule})
            for rule in raw_rules
        )
        fusion_rules = tuple(
            FusionRule.from_data({"target": target_name, **rule})
            for rule in raw_fusion_rules
        )
        implementations = tuple(KernelImplementationSpec(**impl) for impl in raw_implementations)
        catalog = CatalogConfig(**raw_catalog)
        fusion = FusionProfile(**raw_fusion, rules=fusion_rules)
        policy_thresholds = PolicyThresholds(**raw_thresholds)
        return HardwareModel(
            compute=ComputeUnitSpec(**data.pop("compute")),
            memory_hierarchy=tuple(MemoryTierSpec(**({"bandwidth_gbps": None} | tier)) for tier in data.pop("memory")),
            calibration=CostCalibration(**data.pop("calibration", {})),
            fusion=fusion,
            schedule_rules=schedule_rules,
            implementations=implementations,
            catalog=catalog,
            policy_thresholds=policy_thresholds,
            **data,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid hardware model {path}: {error}") from error
