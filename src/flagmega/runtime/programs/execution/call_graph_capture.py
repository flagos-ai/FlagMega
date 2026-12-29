# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Captured call graph metadata."""

from __future__ import annotations

from typing import NamedTuple


class _CapturedCallGraph(NamedTuple):
    graph: object
    bindings: tuple[object, ...]
    stream: object
    pre_graph: object = None
    post_graph: object = None
    native_graph: object = None
