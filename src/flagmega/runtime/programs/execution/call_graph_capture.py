# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Captured call graph metadata and expert-bank graph ownership."""

from __future__ import annotations

from typing import NamedTuple

from flagmega.errors import RuntimeContractError


class _CapturedCallGraph(NamedTuple):
    graph: object
    bindings: tuple[object, ...]
    stream: object
    pre_graph: object = None
    post_graph: object = None
    native_graph: object = None

class _ExpertBankCapture:
    """A CUDA graph whose address lifetime is subordinate to its bank context."""

    def __init__(self, owner, graph, arguments):
        self._owner = owner
        self._graph = graph
        self._arguments = arguments

    def replay(self, *, stream=None):
        owner = self._owner
        with owner._bank_lock:
            if self._graph is None:
                raise RuntimeContractError("Expert bank capture is closed.")
            with owner._bank_submission(stream):
                self._graph.replay()

    def _reset(self):
        self._graph.reset()
        self._graph = None
        self._arguments = ()

    def close(self):
        with self._owner._bank_lock:
            if self._graph is None:
                return
            self._owner._bank_stream.synchronize()
            self._reset()
            self._owner._bank_capture = None
