# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks that example 03's figures are reproducible from pinned data.

Each figure source pins its derived data and rendering template by SHA-256.
The tracked renderer must validate those pins and reproduce the committed SVG
byte for byte. This is the same renderer the benchmark workflow uses, so the
test fails if a figure is edited by hand or its source drifts.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPOSITORY = Path(__file__).resolve().parents[2]
EXAMPLE = (
    REPOSITORY / "examples" / "03-qwen3.8-27b-iq4" / "nvidia-rtx5060ti"
)
FIGURES = EXAMPLE / "figures"
DATA = FIGURES / "data"
SOURCES = sorted((FIGURES / "sources").glob("*.json"))
RENDERER = (
    REPOSITORY
    / "skills"
    / "flagmega-developer"
    / "scripts"
    / "render_workspace_figures.py"
)
ARTIFACT_HASH = (
    "b8be8758f496c07430025ec0443ac73138c9782cb7337fc7abd7cee9a97bb2ab"
)
SVG_NAMESPACE = "http://www.w3.org/2000/svg"
RENDERER_MODULE = "example_03_render_workspace_figures"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_id(path: Path) -> str:
    return path.stem


@pytest.fixture(scope="module")
def renderer() -> Iterator[ModuleType]:
    scripts = str(RENDERER.parent)
    sys.path.insert(0, scripts)
    try:
        spec = importlib.util.spec_from_file_location(RENDERER_MODULE, RENDERER)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[RENDERER_MODULE] = module
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(RENDERER_MODULE, None)
        sys.path.remove(scripts)


@pytest.mark.parametrize("source_path", SOURCES, ids=_source_id)
def test_figure_source_pins_match_its_inputs(source_path: Path) -> None:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    assert source["schema_version"] == 1
    assert source["synthetic"] is False

    pins = source["provenance"]
    assert pins
    for pin in pins:
        target = (source_path.parent / pin["path"]).resolve()
        assert target.is_file(), f"{source_path.name} pins missing {pin['path']}"
        assert _sha256(target) == pin["sha256"]

    binding = source["template_binding"]
    template = (REPOSITORY / binding["path"]).resolve()
    assert template.is_file()
    assert _sha256(template) == binding["sha256"]
    assert _sha256(RENDERER) == binding["renderer_sha256"]


@pytest.mark.parametrize("source_path", SOURCES, ids=_source_id)
def test_figure_source_renders_the_committed_svg(
    source_path: Path, renderer: ModuleType
) -> None:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    renderer.validate(source, source_path)
    rendered = renderer.render(source)
    committed = FIGURES / f"{source_path.stem}.svg"
    assert committed.is_file()
    assert rendered.encode() == committed.read_bytes()


def test_committed_figures_are_well_formed_svg() -> None:
    figures = sorted(FIGURES.glob("*.svg"))
    assert figures
    for figure in figures:
        root = ET.fromstring(figure.read_bytes())
        assert root.tag == f"{{{SVG_NAMESPACE}}}svg"
        assert int(root.get("width", "0")) > 0
        assert int(root.get("height", "0")) > 0


def test_figure_data_describes_a_single_artifact() -> None:
    hashes: set[str] = set()

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            artifact_hash = value.get("artifact_semantic_hash")
            if artifact_hash is not None:
                hashes.add(artifact_hash)
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    for name in (
        "whole-model.json",
        "backend-comparison.json",
        "kernel-spans.json",
    ):
        collect(json.loads((DATA / name).read_text(encoding="utf-8")))
    assert hashes == {ARTIFACT_HASH}


def test_whole_model_throughput_matches_median_latency() -> None:
    data = json.loads((DATA / "whole-model.json").read_text(encoding="utf-8"))
    assert data["tokens"] == 1
    assert data["iterations"] == 25
    assert data["ms_min"] <= data["ms_median"] <= data["ms_max"]
    assert data["tokens_per_second"] == round(1000 / data["ms_median"], 3)


def test_backend_comparison_plain_decode_matches_whole_model() -> None:
    whole = json.loads((DATA / "whole-model.json").read_text(encoding="utf-8"))
    comparison = json.loads(
        (DATA / "backend-comparison.json").read_text(encoding="utf-8")
    )
    plain = comparison["flagmega"]["plain_decode"]
    assert plain["ms_median"] == whole["ms_median"]
    assert plain["tokens_per_second"] == whole["tokens_per_second"]


def test_kernel_spans_stay_inside_the_capture_window() -> None:
    data = json.loads((DATA / "kernel-spans.json").read_text(encoding="utf-8"))
    start, end = data["window_ns"]
    assert 0 <= start < end
    assert data["invocation"] == "t1-decode-replay-0"

    intervals = [
        interval for lane in data["lanes"] for interval in lane["intervals"]
    ]
    assert intervals
    for interval_start, interval_end in intervals:
        assert start <= interval_start <= interval_end <= end


def test_graph_trace_and_kernel_spans_describe_the_same_capture() -> None:
    trace = json.loads(
        (FIGURES / "sources" / "graph-trace.json").read_text(encoding="utf-8")
    )
    spans = json.loads((DATA / "kernel-spans.json").read_text(encoding="utf-8"))
    assert trace["invocation"] == spans["invocation"]
    assert trace["window_ns"] == spans["window_ns"]
