# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense segment replay and staged kernel arguments."""

from __future__ import annotations

from flagmega.runtime.core.tensor_abi import _torch
from flagmega.runtime.hal import device_graph_cls, device_namespace


def _replay_dense_segment(graphs, stream, begin, end, launch, *, device=None):
    key = (begin, end)
    if key not in graphs:
        torch = _torch()
        resolved_device = device if device is not None else getattr(stream, "device", None)
        namespace = device_namespace(torch, resolved_device)
        graph_cls = device_graph_cls(torch, resolved_device)
        if namespace is None or graph_cls is None:
            graphs[key] = None
        else:
            graph = graph_cls()
            try:
                # Scratch, argument bindings and grids are already prepared.
                # Capture directly to avoid the graph context's device-wide sync.
                with namespace.stream(stream):
                    graph.capture_begin(capture_error_mode="thread_local")
                    try:
                        for index in range(begin, end):
                            launch(index)
                    finally:
                        graph.capture_end()
            except RuntimeError:
                graphs[key] = None
            else:
                graphs[key] = graph
    graph = graphs[key]
    if graph is None:
        return False
    graph.replay()
    return True

class _DynamicWeightStagedProgram:
    """Wrap a cold-staged PreparedKernel whose staging-weight pointer is bound per prefill."""

    _accepts_stage_weights = True

    def __init__(self, prepared, bindings, dynamic_indices, root_dynamic_indices, *, static_roots=None):
        self.prepared = prepared
        self._bindings = None if bindings is None else tuple(bindings[i] for i in dynamic_indices)
        self._root_dynamic = tuple(root_dynamic_indices)
        self._static_roots = {} if static_roots is None else dict(static_roots)

    def __getattr__(self, name):
        return getattr(self.prepared, name)

    def launch(self, *arguments, stage_weights=None, stream=None, **options):
        if self._bindings is None:
            self.prepared.launch(*arguments, stage_weights, stream=stream, **options)
            return
        from flagmega.runtime.backends.triton.program_arguments import project_arguments

        roots = {**self._static_roots, **dict(zip(self._root_dynamic, arguments, strict=True))}
        self.prepared.launch(*project_arguments(self._bindings, roots), stage_weights, stream=stream, **options)
