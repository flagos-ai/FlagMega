# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for analysis document comparisons and CLI output."""

import json

import pytest

from flagmega.analyze import ANALYSIS_DIFF_SCHEMA, ANALYSIS_SCHEMA, diff_analysis_documents, render_diff_report
from flagmega.cli import main
from flagmega.errors import FlagMegaError


def _document(kind, metric, value, fingerprints=()):
    container, key = ("kernels", "entry_symbol") if kind == "artifact" else ("programs", "symbol")
    return {
        "schema": ANALYSIS_SCHEMA, "subject": {"kind": kind},
        "facts": {container: [{key: "kernel_a", metric: value}, {key: "stable", metric: 12}]},
        "findings": [{"fingerprint": fp, "rule": "test/rule", "location": {"entry_symbol": "kernel_a"}}
                     for fp in fingerprints],
    }


@pytest.mark.parametrize(("kind", "metric"), [("cubin", "registers"), ("artifact", "maxnreg"),
                                             ("ttgir", "convert_layout_count")])
def test_diff_tracks_metrics_and_fingerprints(kind, metric):
    first = _document(kind, metric, 40, ["unchanged", "gone"])
    second = _document(kind, metric, 32, ["new", "unchanged"])
    delta = diff_analysis_documents(first, second)
    assert delta["schema"] == ANALYSIS_DIFF_SCHEMA
    assert delta["findings"]["unchanged_count"] == 1
    assert [row["fingerprint"] for row in delta["findings"]["added"]] == ["new"]
    assert [row["fingerprint"] for row in delta["findings"]["removed"]] == ["gone"]
    assert delta["program_deltas"] == [
        {"symbol": "kernel_a", "specialization": 1, "status": "changed",
         "metrics": {metric: {"lhs": 40, "rhs": 32, "delta": -8}}},
    ]
    assert "stable" not in render_diff_report(delta)
    with pytest.raises(FlagMegaError, match="subject kinds"):
        diff_analysis_documents(first, _document("ttgir" if kind != "ttgir" else "artifact", metric, 42))
    with pytest.raises(FlagMegaError, match="schema"):
        diff_analysis_documents(first, {})


def test_diff_cli(tmp_path, capsys):
    first, second, output = (tmp_path / name for name in ("first.json", "second.json", "report.md"))
    first.write_text(json.dumps(_document("ttgir", "num_warps", 8)))
    second.write_text(json.dumps(_document("ttgir", "num_warps", 4)))
    args = ["analyze", "diff", "--lhs", str(first), "--rhs", str(second)]
    assert main([*args, "--json"]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["command"] == "analyze.diff"
    assert envelope["diff"]["program_deltas"][0]["metrics"]["num_warps"]["delta"] == -4
    assert main([*args, "--format", "markdown", "--output", str(output)]) == 0
    assert "# Analysis diff (ttgir)" in capsys.readouterr().out
    assert "`num_warps`" in output.read_text()


def test_custom_subject_registry_drives_engine_and_diff():
    from dataclasses import dataclass

    from flagmega.analyze.core import (
        AnalysisRegistry,
        Finding,
        Rule,
        RulePack,
        SubjectDescriptor,
        diff_analysis_documents as core_diff,
        run_subject_analysis,
    )

    @dataclass(frozen=True)
    class _Item:
        name: str
        score: int

    @dataclass(frozen=True)
    class _Facts:
        items: tuple[_Item, ...]

        def to_data(self):
            return {"items": [{"name": item.name, "score": item.score} for item in self.items]}

    registry = AnalysisRegistry()
    registry.register_subject(
        SubjectDescriptor(
            kind="custom",
            container_key="items",
            identity_key="name",
            diff_metrics=("score",),
        )
    )
    registry.register_pack(
        RulePack(
            name="custom-v1",
            version="1",
            subject="custom",
            description="Synthetic custom subject pack.",
            rules=(
                Rule(
                    name="custom/high-score",
                    severity="warning",
                    description="Flags high score items.",
                    remedy="Reduce score.",
                    check=lambda _facts, item: (
                        (
                            Finding(
                                rule="custom/high-score",
                                severity="warning",
                                location={"entry_symbol": item.name},
                                evidence={"score": item.score},
                            ),
                        )
                        if item.score > 10
                        else ()
                    ),
                ),
            ),
        )
    )

    lhs_doc = run_subject_analysis(
        registry,
        subject_kind="custom",
        facts=_Facts((_Item("op_a", 12),)),
        programs=(_Item("op_a", 12),),
        subject={"kind": "custom"},
    ).to_data()
    rhs_doc = run_subject_analysis(
        registry,
        subject_kind="custom",
        facts=_Facts((_Item("op_a", 4),)),
        programs=(_Item("op_a", 4),),
        subject={"kind": "custom"},
    ).to_data()
    diff = core_diff(lhs_doc, rhs_doc, registry=registry)
    assert diff["kind"] == "custom"
    assert len(diff["findings"]["removed"]) == 1
    assert diff["program_deltas"] == [
        {
            "symbol": "op_a",
            "specialization": 1,
            "status": "changed",
            "metrics": {"score": {"lhs": 12, "rhs": 4, "delta": -8}},
        }
    ]
