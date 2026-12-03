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
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

REPOSITORY = Path(__file__).resolve().parents[2]
EXAMPLE = (
    REPOSITORY / "examples" / "03-qwen3.8-27b-iq4" / "nvidia-rtx5060ti"
)
FIGURES = EXAMPLE / "figures"
SOURCES = sorted((FIGURES / "sources").glob("*.json"))
RENDERER = (
    REPOSITORY
    / "skills"
    / "flagmega-developer"
    / "scripts"
    / "render_workspace_figures.py"
)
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
