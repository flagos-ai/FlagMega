# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Example 03's figures re-render byte for byte from their pinned sources.

Each committed SVG must be exactly what the maintained renderer draws from its
source JSON, and the source must still bind a packaged template and pin data
files that are present and unchanged. Run from a directory other than the
repository root, so a cwd-relative template lookup cannot pass by accident.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from flagmega.optimize.render import workspace as renderer

FIGURES = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "03-qwen3.8-27b-iq4"
    / "nvidia-rtx5060ti"
    / "figures"
)
# The three capture figures come from the example's own capture data; the two
# run figures are the optimization run's record, published by
# `flagmega opt figures publish` in tokens/s.
NAMES = (
    "graph-trace",
    "operator-latency",
    "backend-comparison",
    "history",
    "comparison",
)


@pytest.mark.parametrize("name", NAMES)
def test_each_figure_rerenders_byte_for_byte(name, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    source = FIGURES / "sources" / f"{name}.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    assert data["synthetic"] is False
    assert data["template_binding"]["source"] == "package"
    renderer.validate(data, source)
    assert renderer.render(data) == (FIGURES / f"{name}.svg").read_text(encoding="utf-8")
