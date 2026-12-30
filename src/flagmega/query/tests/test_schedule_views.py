# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for schedule table, ASCII decision tree, Mermaid, and MkDocs page views."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from flagmega.query import (
    query_schedule,
    render_schedule_mermaid,
    render_schedule_pages,
    render_schedule_table,
    render_schedule_tree,
    target_schedule_page_uris,
)

ROOT = Path(__file__).resolve().parents[4]


def test_schedule_table_tree_and_mermaid_views_on_sm120():
    result = query_schedule(ROOT, target="nvidia-sm120", op_kind="matmul")
    table = render_schedule_table(result)
    assert "[nvidia-sm120 · matmul]" in table
    assert "sm120_nvfp4_mma_w4a4" in table
    assert "nvidia_dp4a" in table

    md_table = render_schedule_table(result, markdown=True, include_rationale=True)
    assert "| variant |" in md_table
    assert "`sm120_nvfp4_mma_w4a4`" in md_table

    tree = render_schedule_tree(result)
    assert "nvidia-sm120" in tree
    assert "op=matmul" in tree
    assert "w=nvfp4" in tree
    assert "sm120_nvfp4_mma_w4a4" in tree

    mermaid = render_schedule_mermaid(result)
    assert mermaid.startswith("flowchart TD\n")
    assert "sm120_nvfp4_mma_w4a4" in mermaid
    assert "-->" in mermaid


def test_cli_query_schedule_format_flags():
    for fmt, marker in (
        ("table", "[nvidia-sm120 · matmul]"),
        ("tree", "op=matmul"),
        ("mermaid", "flowchart TD"),
    ):
        run = subprocess.run(
            [
                sys.executable, "-m", "flagmega", "query", "schedule",
                "--target", "nvidia-sm120", "--op-kind", "matmul", "--format", fmt,
            ],
            capture_output=True, text=True, check=True,
        )
        assert marker in run.stdout


def test_render_schedule_pages_covers_all_bundled_targets():
    pages = render_schedule_pages(ROOT, github_ref="testref")
    uris = target_schedule_page_uris(ROOT)
    assert "vendors/schedules/index.md" in pages
    assert len(pages) == len(uris)
    index = pages["vendors/schedules/index.md"]
    assert "nvidia-sm120" in index
    assert "flagmega query schedule --target nvidia-sm120 --format tree" in index

    sm120_page = pages["vendors/schedules/nvidia-sm120.md"]
    assert "src/flagmega/compiler/targets/nvidia/sm120.toml" in sm120_page
    assert "testref" in sm120_page
    assert "multi_cta_min_bytes=32768" in sm120_page
    assert "```mermaid" in sm120_page
    assert "flowchart TD" in sm120_page
    assert "`sm120_nvfp4_mma_w4a4`" in sm120_page
