# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense segment replay and staged kernel arguments."""

from __future__ import annotations

from flagmega.runtime.entries.tensor_abi import _torch


def _replay_dense_segment(graphs, stream, begin, end, launch):
    key = (begin, end)
    if key not in graphs:
        cuda = _torch().cuda
        graph = cuda.CUDAGraph()
        try:
            # Scratch, argument bindings and grids are already prepared.
            # Capture directly to avoid the graph context's device-wide sync.
            with cuda.stream(stream):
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
        from flagmega.runtime.programs.program_arguments import project_arguments

        roots = {**self._static_roots, **dict(zip(self._root_dynamic, arguments, strict=True))}
        self.prepared.launch(*project_arguments(self._bindings, roots), stage_weights, stream=stream, **options)
