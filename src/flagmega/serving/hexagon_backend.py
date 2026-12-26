# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Chat compatibility for explicit groups of split Hexagon artifacts."""

from flagmega.runtime.hal.hexagon.pipeline_part import HexagonPart as HexagonPart
from flagmega.runtime.hal.hexagon.pipeline_part import read_rdata as read_rdata
from flagmega.runtime.programs.execution.hexagon_parts import _run_pipeline_chain as _run_pipeline_chain
from flagmega.runtime.programs.execution.hexagon_parts import _wire_session_chains as _wire_session_chains
from flagmega.runtime.programs.execution.hexagon_pipeline import HexagonPipelineRuntime
from flagmega.serving.sampling import SamplingConfig, sample_logits


class HexagonPipelineBackend(HexagonPipelineRuntime):
    def __init__(self, parts, *, sampling=None, **options):
        import torch

        sampling = sampling if sampling is not None else SamplingConfig()
        self.sampling = sampling
        self.generator = torch.Generator().manual_seed(sampling.seed)
        super().__init__(parts, **options)

    def sample(self):
        self._require_open()
        if not self._has_logits:
            raise ValueError("Sampling requires logits from the current prefix")
        if self.sampling.temperature != 0:
            return int(sample_logits(self.logits.reshape(1, -1), self.sampling, generator=self.generator).item())
        return int(self.token.reshape(-1)[0])
