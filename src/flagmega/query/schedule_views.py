# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact table, ASCII decision tree, Mermaid flowchart, and MkDocs page renderers for schedule TOMLs."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from flagmega.lint.core.sources import SOURCE_DIRECTORY
from flagmega.query.schedule import load_target_toml, query_fusion, query_schedule

_GITHUB = "https://github.com/flagos-ai/FlagMega"
_OPEN_UPPER = 1_048_576


def _fmt_range(bounds: Any) -> str:
    if bounds is None:
        return ""
    if isinstance(bounds, int):
        return str(bounds)
    low, high = int(bounds[0]), int(bounds[1])
    if low == high:
        return str(low)
    if high >= _OPEN_UPPER:
        return f"{low}.."
    return f"{low}..{high}"


def _fmt_extra(extra: Any) -> str:
    if not extra:
        return ""
    items = sorted(extra.items()) if isinstance(extra, dict) else list(extra)
    return ", ".join(f"{k}={v}" for k, v in items)


def _fmt_tile(rule: dict[str, Any]) -> str:
    return f"{rule.get('tile_m', 1)}x{rule.get('tile_n', 1)}x{rule.get('tile_k', 1)}"


def _rule_condition(rule: dict[str, Any]) -> str:
    parts: list[str] = []
    for label, key in (
        ("M", "m_range"),
        ("N", "n_range"),
        ("K", "k_range"),
        ("bytes", "nbytes_range"),
        ("elems", "elements_range"),
    ):
        text = _fmt_range(rule.get(key))
        if text:
            parts.append(f"{label}={text}")
    if rule.get("fusion_role"):
        parts.append(f"fusion={rule['fusion_role']}")
    return ", ".join(parts) if parts else "default (*)"


def _rule_leaf(rule: dict[str, Any]) -> str:
    variant = rule.get("variant") or "*"
    parts = [f"tile={_fmt_tile(rule)}", f"w={rule.get('num_warps', 1)}"]
    stages = int(rule.get("num_stages", 1))
    if stages > 1:
        parts.append(f"s={stages}")
    split_k = int(rule.get("split_k", 1))
    if split_k > 1:
        parts.append(f"sk={split_k}")
    if rule.get("maxnreg"):
        parts.append(f"reg={rule['maxnreg']}")
    if rule.get("use_pdl"):
        parts.append("pdl")
    extra = _fmt_extra(rule.get("extra_params"))
    if extra:
        parts.append(extra)
    return f"{variant} ({' '.join(parts)})"


def _encoding_bucket(rule: dict[str, Any]) -> str:
    parts: list[str] = []
    if rule.get("weight_encoding"):
        parts.append(f"w={rule['weight_encoding']}")
    if rule.get("activation_encoding"):
        parts.append(f"a={rule['activation_encoding']}")
    if rule.get("dtype"):
        parts.append(str(rule["dtype"]))
    return " / ".join(parts) if parts else "any"


def _group_rules(rules: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rule in rules:
        target = str(rule.get("target") or "*")
        op_kind = str(rule.get("op_kind") or "*")
        grouped[(target, op_kind)].append(rule)
    return grouped


def _table_columns(rules: list[dict[str, Any]], *, include_rationale: bool) -> list[tuple[str, Any]]:
    candidates: list[tuple[str, Any, bool]] = [
        ("variant", lambda r: str(r.get("variant") or "*"), True),
        ("dtype", lambda r: str(r.get("dtype") or ""), False),
        ("w_enc", lambda r: str(r.get("weight_encoding") or ""), False),
        ("a_enc", lambda r: str(r.get("activation_encoding") or ""), False),
        ("fusion", lambda r: str(r.get("fusion_role") or ""), False),
        ("M", lambda r: _fmt_range(r.get("m_range")), False),
        ("N", lambda r: _fmt_range(r.get("n_range")), False),
        ("K", lambda r: _fmt_range(r.get("k_range")), False),
        ("bytes", lambda r: _fmt_range(r.get("nbytes_range")), False),
        ("elems", lambda r: _fmt_range(r.get("elements_range")), False),
        ("tile", _fmt_tile, True),
        ("sk", lambda r: str(r["split_k"]) if int(r.get("split_k", 1)) > 1 else "", False),
        ("warps", lambda r: str(r.get("num_warps", 1)), True),
        ("stages", lambda r: str(r["num_stages"]) if int(r.get("num_stages", 1)) > 1 else "", False),
        ("reg", lambda r: str(r["maxnreg"]) if r.get("maxnreg") else "", False),
        ("pdl", lambda r: "yes" if r.get("use_pdl") else "", False),
        ("extra", lambda r: _fmt_extra(r.get("extra_params")), False),
    ]
    if include_rationale:
        candidates.append(("rationale", lambda r: str(r.get("rationale") or ""), False))
    active: list[tuple[str, Any]] = []
    for name, getter, required in candidates:
        if required or any(getter(rule) for rule in rules):
            active.append((name, getter))
    return active


def _md_cell(value: str, *, code: bool = False) -> str:
    cleaned = value.replace("|", "\\|").replace("\n", " ").strip()
    if not cleaned:
        return "-"
    return f"`{cleaned}`" if code else cleaned


def _format_plain_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    header_line = "  ".join(headers[i].ljust(widths[i]) for i in range(len(headers)))
    sep_line = "  ".join("-" * widths[i] for i in range(len(headers)))
    body = [
        "  ".join((row[i] or "-").ljust(widths[i]) for i in range(len(headers)))
        for row in rows
    ]
    return [header_line, sep_line, *body]


def _format_md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    code_cols = {"variant", "dtype", "w_enc", "a_enc", "fusion", "M", "N", "K", "bytes", "elems", "tile", "extra"}
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = [_md_cell(row[i], code=headers[i] in code_cols) for i in range(len(headers))]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_schedule_table(
    result: dict[str, Any], *, markdown: bool = False, include_rationale: bool = False,
) -> str:
    """Render schedule query results as compact per-op tables (plain text or Markdown)."""
    rules = list(result.get("rules", ()))
    if not rules:
        return "No matching schedule rules."
    grouped = _group_rules(rules)
    blocks: list[str] = []
    for (target, op_kind), group in grouped.items():
        cols = _table_columns(group, include_rationale=include_rationale)
        headers = [name for name, _ in cols]
        rows = [[getter(rule) or "-" for _, getter in cols] for rule in group]
        if markdown:
            blocks.append(f"### `{op_kind}` ({len(group)} rules)\n\n" + "\n".join(_format_md_table(headers, rows)))
        else:
            title = f"[{target} · {op_kind}] ({len(group)} rules)"
            blocks.append(title + "\n" + "\n".join(_format_plain_table(headers, rows)))
    if result.get("resolved"):
        resolved = result["resolved"]
        summary = f"Resolved: {_rule_leaf(resolved)}  [{_rule_condition(resolved)}]"
        blocks.append(f"\n> {summary}" if markdown else "\n" + summary)
    return "\n\n".join(blocks)


def render_schedule_tree(result: dict[str, Any]) -> str:
    """Render schedule rules as a hierarchical ASCII decision tree."""
    rules = list(result.get("rules", ()))
    if not rules:
        return "No matching schedule rules."
    by_target: dict[str, dict[str, dict[str, list[tuple[int, dict[str, Any]]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for idx, rule in enumerate(rules):
        by_target[str(rule.get("target") or "*")][str(rule.get("op_kind") or "*")][_encoding_bucket(rule)].append(
            (idx, rule)
        )
    lines: list[str] = []
    for target, ops in by_target.items():
        lines.append(target)
        op_items = list(ops.items())
        for op_i, (op_kind, encs) in enumerate(op_items):
            op_last = op_i == len(op_items) - 1
            lines.append(f"{'└── ' if op_last else '├── '}op={op_kind}")
            op_prefix = "    " if op_last else "│   "
            enc_items = list(encs.items())
            for enc_i, (enc, entries) in enumerate(enc_items):
                enc_last = enc_i == len(enc_items) - 1
                lines.append(f"{op_prefix}{'└── ' if enc_last else '├── '}{enc}")
                enc_prefix = op_prefix + ("    " if enc_last else "│   ")
                for r_i, (idx, rule) in enumerate(entries):
                    r_last = r_i == len(entries) - 1
                    cond = _rule_condition(rule)
                    leaf = _rule_leaf(rule)
                    lines.append(f"{enc_prefix}{'└── ' if r_last else '├── '}#{idx} {cond} -> {leaf}")
    if result.get("resolved"):
        lines.append(f"\nResolved: {_rule_leaf(result['resolved'])}")
    return "\n".join(lines)


def _mermaid_label(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ")


def render_schedule_mermaid(result: dict[str, Any], *, title: str | None = None) -> str:
    """Render schedule rules as a valid Mermaid ``flowchart TD`` decision tree."""
    rules = list(result.get("rules", ()))
    if not rules:
        return 'flowchart TD\n    n0["No matching schedule rules"]'
    counter = 0

    def next_id() -> str:
        nonlocal counter
        nid = f"n{counter}"
        counter += 1
        return nid

    by_target: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for rule in rules:
        by_target[str(rule.get("target") or "*")][str(rule.get("op_kind") or "*")][_encoding_bucket(rule)].append(rule)

    lines = ["flowchart TD"]
    single_target = len(by_target) == 1
    root_label = title or (next(iter(by_target)) if single_target else "Schedule Dispatch")
    root_id = next_id()
    lines.append(f'    {root_id}["{_mermaid_label(root_label)}"]')

    for target, ops in by_target.items():
        target_id = root_id if single_target else next_id()
        if not single_target:
            lines.append(f'    {target_id}["{_mermaid_label(target)}"]')
            lines.append(f"    {root_id} --> {target_id}")
        for op_kind, encs in ops.items():
            op_id = next_id()
            lines.append(f'    {op_id}["{_mermaid_label(f"op: {op_kind}")}"]')
            lines.append(f"    {target_id} --> {op_id}")
            for enc, group in encs.items():
                parent_id = op_id
                if enc != "any" or len(encs) > 1:
                    enc_id = next_id()
                    lines.append(f'    {enc_id}["{_mermaid_label(enc)}"]')
                    lines.append(f"    {op_id} --> {enc_id}")
                    parent_id = enc_id
                for rule in group:
                    leaf_id = next_id()
                    cond = _mermaid_label(_rule_condition(rule))
                    leaf = _mermaid_label(_rule_leaf(rule))
                    lines.append(f'    {leaf_id}["{leaf}"]')
                    lines.append(f'    {parent_id} -->|"{cond}"| {leaf_id}')
    return "\n".join(lines)


def _render_target_schedule_page(
    root: Path, item: dict[str, Any], fusion_info: dict[str, Any], *, github_ref: str,
) -> str:
    profile = item["profile"]
    target = profile["target_name"]
    toml_rel = profile["path"]
    toml_url = f"{_GITHUB}/blob/{github_ref}/{toml_rel}"
    compute = profile["compute"]
    thresholds = profile.get("policy_thresholds") or {}
    rules = item["schedule_rules"]

    lines = [
        f"# `{target}` Schedule & Fusion Rules",
        "",
        f"Auto-generated from [`{toml_rel}`]({toml_url}) during MkDocs build. "
        "Edit the TOML source of truth rather than this page.",
        "",
        "Back to [All Target Schedules](index.md).",
        "",
        "## Hardware Profile & Policy Thresholds",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Reference device | {profile['reference_device'] or '-'} |",
        f"| Execution model | `{profile['execution_model']}` |",
        f"| Compute units | `{compute.get('count', '-')}` × `{compute.get('name', '-')}` "
        f"(warp/lane `{compute.get('warp_or_lane_width', '-')}`, "
        f"max blocks/unit `{compute.get('max_blocks_per_unit', '-')}`) |",
        f"| Features | {_md_cell(', '.join(profile['features']), code=True)} |",
        f"| Quant encodings | {_md_cell(', '.join(profile['quant_encodings']), code=True)} |",
    ]
    if thresholds:
        thresh_str = ", ".join(f"{k}={v}" for k, v in sorted(thresholds.items()))
        lines.append(f"| `[policy_thresholds]` | `{thresh_str}` |")

    lines.extend(["", "## Schedule Rules (Compact Tables & Decision Trees)", ""])
    if not rules:
        lines.append("No target-specific `[[schedule_rules]]` declared (uses portable heuristics + `ScheduleSolver`).")
    else:
        grouped = _group_rules(rules)
        for (_, op_kind), group in grouped.items():
            sub_result = {"rules": group}
            lines.append(render_schedule_table(sub_result, markdown=True, include_rationale=True))
            lines.extend([
                "",
                f"#### `{op_kind}` Decision Tree",
                "",
                "```mermaid",
                render_schedule_mermaid(sub_result, title=f"{target} · {op_kind}"),
                "```",
                "",
            ])

    fusion_rules = fusion_info.get("rules", [])
    disabled = profile.get("disabled_graph_rewrites", [])
    lines.extend(["## Fusion Policy", ""])
    if disabled:
        lines.append(f"- **Disabled graph rewrites**: `{', '.join(disabled)}`")
    fusion_cfg = profile.get("fusion") or {}
    if fusion_cfg:
        cfg_str = ", ".join(f"{k}={v}" for k, v in sorted(fusion_cfg.items()))
        lines.append(f"- **`[fusion]` parameters**: `{cfg_str}`")
    if fusion_rules:
        lines.extend([
            "",
            "| pattern | action | dtype | weight_enc | rationale |",
            "| --- | --- | --- | --- | --- |",
        ])
        for frule in fusion_rules:
            lines.append(
                "| "
                + " | ".join((
                    _md_cell(str(frule.get("pattern") or "*"), code=True),
                    _md_cell(str(frule.get("action") or ""), code=True),
                    _md_cell(str(frule.get("dtype") or ""), code=True),
                    _md_cell(str(frule.get("weight_encoding") or ""), code=True),
                    _md_cell(str(frule.get("rationale") or "")),
                ))
                + " |"
            )
    elif not disabled and not fusion_cfg:
        lines.append("Uses default portable `FusionPolicy` thresholds.")
    lines.append("")
    return "\n".join(lines)


def render_schedule_pages(repo_root: Path | str, *, github_ref: str = "main") -> dict[str, str]:
    """Generate live Markdown schedule tables and Mermaid decision trees for MkDocs."""
    root = Path(repo_root)
    targets_root = root / SOURCE_DIRECTORY / "compiler/targets"
    loaded = [load_target_toml(root, path) for path in sorted(targets_root.glob("*/*.toml"))]
    pages: dict[str, str] = {}

    index_lines = [
        "# Live Target Schedules & Decision Trees",
        "",
        "All tables and Mermaid decision trees below are generated directly from "
        "`src/flagmega/compiler/targets/<vendor>/<arch>.toml` (with `extends` bases resolved) at docs build time.",
        "",
        "Inspect the same views locally in your terminal:",
        "",
        "```sh",
        "flagmega query schedule --target nvidia-sm120 --format table",
        "flagmega query schedule --target nvidia-sm120 --format tree",
        "flagmega query schedule --target nvidia-sm120 --format mermaid",
        "```",
        "",
        "| Target | Reference Device | Model | Units | `multi_cta_min_bytes` | Sched | Fusion | Source |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in loaded:
        profile = item["profile"]
        target = profile["target_name"]
        fusion_info = query_fusion(root, target=target)
        uri = f"vendors/schedules/{target}.md"
        pages[uri] = _render_target_schedule_page(root, item, fusion_info, github_ref=github_ref)
        thresholds = profile.get("policy_thresholds") or {}
        multi_cta = str(thresholds.get("multi_cta_min_bytes", "-"))
        toml_url = f"{_GITHUB}/blob/{github_ref}/{profile['path']}"
        index_lines.append(
            f"| [`{target}`]({target}.md) "
            f"| {profile['reference_device'] or '-'} "
            f"| `{profile['execution_model']}` "
            f"| {profile['compute'].get('count', '-')} "
            f"| `{multi_cta}` "
            f"| {len(item['schedule_rules'])} "
            f"| {len(fusion_info['rules'])} "
            f"| [`toml`]({toml_url}) |"
        )
    index_lines.append("")
    pages["vendors/schedules/index.md"] = "\n".join(index_lines)
    return pages


def target_schedule_page_uris(repo_root: Path | str) -> tuple[str, ...]:
    """Return sorted HTML page paths expected under the built MkDocs site."""
    root = Path(repo_root)
    targets_root = root / SOURCE_DIRECTORY / "compiler/targets"
    names = sorted(load_target_toml(root, path)["profile"]["target_name"] for path in targets_root.glob("*/*.toml"))
    return ("vendors/schedules/index.html", *(f"vendors/schedules/{name}/index.html" for name in names))


__all__ = [
    "query_schedule",
    "render_schedule_mermaid",
    "render_schedule_pages",
    "render_schedule_table",
    "render_schedule_tree",
    "target_schedule_page_uris",
]
