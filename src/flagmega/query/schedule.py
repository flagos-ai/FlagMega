# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only hardware TOML, schedule-rule, and fusion-policy inspection for `flagmega query`."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

from flagmega.lint.core.sources import SOURCE_DIRECTORY


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    depth = 0
    in_str = False
    escape = False
    start = 0
    for idx, ch in enumerate(text):
        if escape:
            escape = False
        elif ch == "\\" and in_str:
            escape = True
        elif ch == '"':
            in_str = not in_str
        elif not in_str:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif ch == sep and depth == 0:
                parts.append(text[start:idx])
                start = idx + 1
    parts.append(text[start:])
    return parts


def _parse_toml_value(raw: str):
    value = raw.strip()
    if value == "true":
        return True
    if value == "false":
        return False
    if value.startswith("{") and value.endswith("}"):
        result = {}
        inner = value[1:-1].strip()
        if inner:
            for item in _split_top_level(inner, ","):
                item = item.strip()
                if not item:
                    continue
                key, item_value = item.split("=", 1)
                result[key.strip().strip('"')] = _parse_toml_value(item_value)
        return result
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_toml_value(item) for item in _split_top_level(inner, ",") if item.strip()]
    return ast.literal_eval(value)


def _bracket_balance(text: str) -> int:
    depth = 0
    in_str = False
    escape = False
    for ch in text:
        if escape:
            escape = False
        elif ch == "\\" and in_str:
            escape = True
        elif ch == '"':
            in_str = not in_str
        elif not in_str:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
    return depth


def _loads_toml(text: str) -> dict:
    try:
        import tomllib

        return tomllib.loads(text)
    except ModuleNotFoundError:
        try:
            import tomli

            return tomli.loads(text)
        except ModuleNotFoundError:
            pass
    root: dict = {}
    current: dict = root
    pending_key: str | None = None
    pending_val = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if pending_key is not None:
            pending_val += " " + line
            if _bracket_balance(pending_val) <= 0:
                current[pending_key] = _parse_toml_value(pending_val)
                pending_key = None
                pending_val = ""
            continue
        if not line or line.startswith("#"):
            continue
        if line.startswith("[[") and line.endswith("]]"):
            name = line[2:-2].strip()
            entry: dict = {}
            root.setdefault(name, []).append(entry)
            current = entry
        elif line.startswith("[") and line.endswith("]"):
            current = root
            for part in line[1:-1].strip().split("."):
                current = current.setdefault(part.strip(), {})
        elif "=" in line:
            key, raw_value = line.split("=", 1)
            key = key.strip().strip('"')
            if _bracket_balance(raw_value) > 0:
                pending_key = key
                pending_val = raw_value.strip()
            else:
                current[key] = _parse_toml_value(raw_value)
    return root


_DICT_SECTIONS = ("compute", "calibration", "fusion", "policy_thresholds", "catalog")
_LIST_UNION_SECTIONS = ("features", "quant_encodings", "disabled_graph_rewrites", "sources")
_RULE_SECTIONS = ("schedule_rules", "fusion_rules", "implementations")


def _merge_docs(base: dict, child: dict) -> dict:
    merged = dict(base)
    for key, value in child.items():
        if key in _DICT_SECTIONS and isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = {**merged[key], **value}
        elif key in _RULE_SECTIONS and isinstance(merged.get(key), list) and isinstance(value, list):
            merged[key] = [*value, *merged[key]]
        elif key in _LIST_UNION_SECTIONS and isinstance(merged.get(key), list) and isinstance(value, list):
            merged[key] = list(dict.fromkeys((*merged[key], *value)))
        else:
            merged[key] = value
    return merged


def _load_toml_with_extends(path: Path, seen: frozenset[Path] = frozenset()) -> dict:
    resolved = path.resolve()
    if resolved in seen:
        raise ValueError(f"Cyclic TOML extends detected at {path}.")
    data = _loads_toml(resolved.read_text(encoding="utf-8"))
    extends = data.pop("extends", None)
    if extends is None:
        return data
    parents = (extends,) if isinstance(extends, str) else tuple(extends)
    merged: dict = {}
    next_seen = seen | {resolved}
    for rel in parents:
        merged = _merge_docs(merged, _load_toml_with_extends(resolved.parent / rel, next_seen))
    return _merge_docs(merged, data)


def _load_op_platform_rules(root: Path, path: Path, target_name: str) -> tuple[list[dict], list[dict]]:
    resolved = path.resolve()
    if len(resolved.parts) < 4 or resolved.parent.parent.name != "targets":
        return [], []
    ops_root = resolved.parent.parent.parent / "ops"
    if not ops_root.is_dir():
        return [], []
    vendor, arch = resolved.parent.name, resolved.stem
    schedule_rules: list[dict] = []
    fusion_rules: list[dict] = []
    for domain in sorted(ops_root.iterdir(), key=lambda p: p.name):
        if not domain.is_dir() or domain.name.startswith((".", "_")):
            continue
        fragment = domain / "codegen" / "platforms" / vendor / f"{arch}.toml"
        if not fragment.is_file():
            continue
        frag_data = _loads_toml(fragment.read_text(encoding="utf-8"))
        frag_rel = fragment.relative_to(root.resolve()).as_posix()
        schedule_rules.extend(
            {"source": frag_rel, "target": target_name, **rule}
            for rule in frag_data.get("schedule_rules", ())
        )
        fusion_rules.extend(
            {"source": frag_rel, "target": target_name, **rule}
            for rule in frag_data.get("fusion_rules", ())
        )
    return schedule_rules, fusion_rules


def load_target_toml(root: Path, path: Path) -> dict:
    """Read one target hardware profile TOML using stdlib-only parsing."""
    data = _load_toml_with_extends(path)
    relative = path.relative_to(root).as_posix()
    target_name = str(data.get("target_name", ""))
    op_rules, op_fusions = _load_op_platform_rules(root, path, target_name)
    base_rules = [{"source": relative, "target": target_name, **rule} for rule in data.get("schedule_rules", ())]
    base_fusions = [{"source": relative, "target": target_name, **rule} for rule in data.get("fusion_rules", ())]
    schedule_rules = [*op_rules, *base_rules]
    fusion_rules = [*op_fusions, *base_fusions]
    profile = {
        "path": relative,
        "target_name": target_name,
        "reference_device": data.get("reference_device", ""),
        "execution_model": data.get("execution_model", ""),
        "features": list(data.get("features", ())),
        "quant_encodings": list(data.get("quant_encodings", ())),
        "disabled_graph_rewrites": list(data.get("disabled_graph_rewrites", ())),
        "compute": data.get("compute", {}),
        "memory": list(data.get("memory", ())),
        "calibration": data.get("calibration", {}),
        "fusion": data.get("fusion", {}),
        "policy_thresholds": data.get("policy_thresholds", {}),
    }
    return {"profile": profile, "schedule_rules": schedule_rules, "fusion_rules": fusion_rules}


def hardware_profile_for(root: Path, vendor: str, arch: str) -> dict | None:
    """Load the bundled hardware TOML for ``vendor/arch`` if present."""
    path = root / SOURCE_DIRECTORY / "compiler/targets" / vendor / f"{arch}.toml"
    return load_target_toml(root, path) if path.is_file() else None


def _external_rules(env_var: str) -> tuple[str | None, list[dict]]:
    configured = os.environ.get(env_var, "").strip()
    if not configured:
        return None, []
    file = Path(configured).expanduser()
    if not file.is_file():
        return configured, []
    text = file.read_text(encoding="utf-8")
    if file.suffix.lower() == ".toml":
        data = _loads_toml(text)
    elif file.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        return configured, []
    return str(file), [{"source": f"external:{file}", **rule} for rule in data.get("rules", ())]


def query_schedule(
    repo_root: Path | str,
    *,
    target: str | None = None,
    variant: str | None = None,
    op_kind: str | None = None,
    weight_encoding: str | None = None,
    dtype: str | None = None,
    m: int | None = None,
    n: int | None = None,
    k: int | None = None,
    nbytes: int | None = None,
    elements: int | None = None,
    allowed_variants: tuple[str, ...] | None = None,
) -> dict:
    """Inspect bundled target TOML hardware limits, calibration, and schedule rules."""
    root = Path(repo_root)
    targets_root = root / SOURCE_DIRECTORY / "compiler/targets"
    loaded = [load_target_toml(root, path) for path in sorted(targets_root.glob("*/*.toml"))]
    known_targets = {item["profile"]["target_name"] for item in loaded}
    if target is not None and target not in known_targets:
        raise ValueError(f"Unknown target {target!r}; available: {', '.join(sorted(known_targets))}.")

    profiles = []
    all_rules: list[dict] = []
    ext_file, ext_rules = _external_rules("FLAGMEGA_SCHEDULE_TUNING_FILE")
    all_rules.extend(ext_rules)
    for item in loaded:
        profile = item["profile"]
        if target is not None and profile["target_name"] != target:
            continue
        compute = profile["compute"]
        profiles.append({
            "target": profile["target_name"],
            "path": profile["path"],
            "reference_device": profile["reference_device"],
            "execution_model": profile["execution_model"],
            "max_blocks_per_unit": compute.get("max_blocks_per_unit"),
            "max_warps_per_block": compute.get("max_warps_per_block"),
            "calibration": profile["calibration"],
            "policy_thresholds": profile["policy_thresholds"],
            "schedule_rules_count": len(item["schedule_rules"]),
        })
        all_rules.extend(item["schedule_rules"])

    def _match(rule: dict, *, exact_variant: bool) -> bool:
        if target is not None and rule.get("target") not in (None, target):
            return False
        if op_kind is not None and rule.get("op_kind") != op_kind:
            return False
        if weight_encoding is not None and str(rule.get("weight_encoding") or "").lower() != weight_encoding.lower():
            return False
        if variant is not None:
            rule_variant = str(rule.get("variant") or "")
            if exact_variant:
                return rule_variant == variant
            return variant.lower() in rule_variant.lower()
        return True

    matched = [rule for rule in all_rules if _match(rule, exact_variant=True)]
    if variant is not None and not matched:
        matched = [rule for rule in all_rules if _match(rule, exact_variant=False)]

    filters = {
        key: value
        for key, value in (
            ("target", target), ("variant", variant), ("op_kind", op_kind),
            ("weight_encoding", weight_encoding), ("dtype", dtype),
            ("m", m), ("n", n), ("k", k), ("nbytes", nbytes), ("elements", elements),
            ("allowed_variants", list(allowed_variants) if allowed_variants else None),
        )
        if value is not None
    }
    resolved = None
    if target is not None and op_kind is not None and any(
        dim is not None for dim in (m, n, k, nbytes, elements)
    ):
        from flagmega.contracts.schedule_solver import ScheduleProblem
        from flagmega.contracts.schedule_tuning import ScheduleTuningRule, ScheduleTuningTable
        from flagmega.ir.types.data_type import DType

        problem = ScheduleProblem(
            op_kind,
            m=m or 1,
            n=n or 1,
            k=k or 1,
            dtype=DType(dtype or "bfloat16"),
            weight_encoding=weight_encoding,
            nbytes=nbytes,
            elements=elements,
        )
        target_rules = tuple(
            ScheduleTuningRule.from_data(rule)
            for rule in all_rules
            if rule.get("target") in (None, target)
        )
        hits = ScheduleTuningTable(rules=target_rules).lookup_rules(
            target, problem, variant=variant, allowed_variants=allowed_variants,
        )
        if hits:
            resolved = hits[0].to_data()
    return {
        "filters": filters,
        "external_tuning_file": ext_file,
        "profiles": profiles,
        "rules": matched,
        **({"resolved": resolved} if resolved is not None else {}),
    }


def query_fusion(
    repo_root: Path | str,
    *,
    target: str | None = None,
    pattern: str | None = None,
    action: str | None = None,
) -> dict:
    """Inspect bundled target TOML fusion profiles, disabled rewrites, and fusion rules."""
    root = Path(repo_root)
    targets_root = root / SOURCE_DIRECTORY / "compiler/targets"
    loaded = [load_target_toml(root, path) for path in sorted(targets_root.glob("*/*.toml"))]
    known_targets = {item["profile"]["target_name"] for item in loaded}
    if target is not None and target not in known_targets:
        raise ValueError(f"Unknown target {target!r}; available: {', '.join(sorted(known_targets))}.")

    profiles = []
    all_rules: list[dict] = []
    ext_file, ext_rules = _external_rules("FLAGMEGA_FUSION_TUNING_FILE")
    all_rules.extend(ext_rules)
    for item in loaded:
        profile = item["profile"]
        if target is not None and profile["target_name"] != target:
            continue
        profiles.append({
            "target": profile["target_name"],
            "path": profile["path"],
            "disabled_graph_rewrites": profile["disabled_graph_rewrites"],
            "fusion": profile["fusion"],
            "fusion_rules_count": len(item["fusion_rules"]),
        })
        all_rules.extend(item["fusion_rules"])

    matched = [
        rule for rule in all_rules
        if (target is None or rule.get("target") in (None, target))
        and (pattern is None or rule.get("pattern") == pattern)
        and (action is None or rule.get("action") == action)
    ]
    filters = {
        key: value
        for key, value in (("target", target), ("pattern", pattern), ("action", action))
        if value is not None
    }
    return {
        "filters": filters,
        "external_tuning_file": ext_file,
        "profiles": profiles,
        "rules": matched,
    }
