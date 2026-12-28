# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Figure derivation, rendering, publishing, and verification."""

from __future__ import annotations

from flagmega.optimize.publishing.figures.bundle import _REPORT_FIGURE_LINK as _REPORT_FIGURE_LINK
from flagmega.optimize.publishing.figures.bundle import collect as collect
from flagmega.optimize.publishing.figures.bundle import publish as publish
from flagmega.optimize.publishing.figures.bundle import verify_report_figures as verify_report_figures
from flagmega.optimize.publishing.figures.comparisons import _comparison as _comparison
from flagmega.optimize.publishing.figures.history import _history as _history
from flagmega.optimize.publishing.figures.operators import kernel_records as kernel_records
from flagmega.optimize.publishing.figures.provenance import FIGURES_DIR as FIGURES_DIR
from flagmega.optimize.publishing.figures.provenance import PHASES as PHASES
from flagmega.optimize.publishing.figures.provenance import PREFILL_THROUGHPUT_METRIC as PREFILL_THROUGHPUT_METRIC
from flagmega.optimize.publishing.figures.provenance import SCENARIO_BREAKDOWN_SCHEMA as SCENARIO_BREAKDOWN_SCHEMA
from flagmega.optimize.publishing.figures.provenance import THROUGHPUT_METRIC as THROUGHPUT_METRIC
from flagmega.optimize.publishing.figures.provenance import THROUGHPUT_UNIT as THROUGHPUT_UNIT
from flagmega.optimize.publishing.figures.provenance import figures_dir as figures_dir
from flagmega.optimize.publishing.figures.render_bundle import dashboard as dashboard
from flagmega.optimize.publishing.figures.render_bundle import derive as derive
from flagmega.optimize.publishing.figures.render_bundle import render_source as render_source
from flagmega.optimize.publishing.figures.render_bundle import template as template
from flagmega.optimize.publishing.figures.scenarios import (
    _extract_prompt_scenario_timings as _extract_prompt_scenario_timings,
)
from flagmega.optimize.publishing.figures.verify import _validate_scenario_breakdown as _validate_scenario_breakdown
from flagmega.optimize.publishing.figures.verify import validate_source as validate_source
from flagmega.optimize.render.workspace import renderer_sha256 as renderer_sha256
