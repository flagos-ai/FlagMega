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
    ComputeUnitSpec as ComputeUnitSpec,
)
from flagmega.contracts.hardware_model import (
    CostCalibration as CostCalibration,
)
from flagmega.contracts.hardware_model import (
    HardwareModel as HardwareModel,
)
from flagmega.contracts.hardware_model import (
    MemoryTierSpec as MemoryTierSpec,
)
from flagmega.contracts.schedule_tuning import ScheduleTuningRule, register_schedule_rules

_SPEC_ROOT = Path(__file__).resolve().parents[1]
_TARGET_ALIASES = {"ascend-910": "ascend/c220", "iluvatar-bi-v150": "iluvatar/bi_v150"}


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
    with path.open("rb") as source:
        data = tomllib.load(source)
    try:
        raw_rules = data.pop("schedule_rules", ())
        raw_fusion_rules = data.pop("fusion_rules", ())
        raw_fusion = dict(data.pop("fusion", {}))
        target_name = data["target_name"]
        schedule_rules = tuple(
            ScheduleTuningRule.from_data({"target": target_name, **rule})
            for rule in raw_rules
        )
        fusion_rules = tuple(
            FusionRule.from_data({"target": target_name, **rule})
            for rule in raw_fusion_rules
        )
        fusion = FusionProfile(**raw_fusion, rules=fusion_rules)
        return HardwareModel(
            compute=ComputeUnitSpec(**data.pop("compute")),
            memory_hierarchy=tuple(MemoryTierSpec(**({"bandwidth_gbps": None} | tier)) for tier in data.pop("memory")),
            calibration=CostCalibration(**data.pop("calibration", {})),
            fusion=fusion,
            schedule_rules=schedule_rules,
            **data,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid hardware model {path}: {error}") from error
