# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind, reset and replay the compiled Qwen4 speculative round."""
from flagmega.errors import RuntimeContractError
from flagmega.runtime.loader import load


class Qwen4SpeculativeRuntime:
    """Keep token, hidden state, page table and cache addresses fixed across replay."""

    def __init__(self, path, *, device='cuda:0', shared_rdata=None):
        import torch

        runtime = load(path, device=device, shared_rdata=shared_rdata)
        meta = runtime.manifest['metadata']
        if meta.get('speculative_decode_phase') != 'round' or runtime.manifest['codegen_backend'] != 'triton-tle':
            raise RuntimeContractError('Expected a compiled Qwen4 MTP round artifact.')
        self.runtime = runtime
        self.steps = meta['speculative_draft_steps']
        self.vocab_size = meta['vocab_size']
        self.torch = torch
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.buffers = {}
        for argument in runtime.external_arguments:
            desc = runtime.buffer_plan.buffer_map[argument['buffer']]
            self.buffers[desc.id] = torch.empty(desc.shape, dtype=getattr(torch, desc.dtype.value), device=device)
        self.arguments = tuple(self.buffers.values())
        outputs = dict(runtime.buffer_plan.entry_outputs)
        entry = runtime.ir_module.function_map[runtime.ir_module.entry]
        self.emitted = self.buffers[outputs[entry.outputs[0]][0]]
        self.count = self.buffers[outputs[entry.outputs[1]][0]]
        self.graph = None
        with torch.cuda.stream(self.stream):
            if 'hc_tickets' in self.buffers:
                # Last-arrival counters are launch generations, not model state.
                # Allocate/initialize once; subsequent reset keeps their history.
                self.buffers['hc_tickets'].zero_()
            self.reset()
            runtime.prepare(*self.arguments)

    def reset(self, *, reverse_pages=False):
        """Clear model and speculative state in place on the replay stream."""
        torch = self.torch
        with torch.cuda.stream(self.stream):
            for name, buffer in self.buffers.items():
                if name != 'hc_tickets':
                    buffer.zero_()
            self.buffers['history.tokens'].fill_(-1)
            self.buffers['feedback.token'].fill_(-1)
            self.buffers['token_override'].fill_(-1)
            pages = self.buffers['block_table']
            values = torch.arange(pages.numel(), dtype=pages.dtype, device=self.device)
            pages.copy_(values.flip(0) if reverse_pages else values)

    def _execute(self):
        self.runtime.run_into(*self.arguments)

    def prefill(self, tokens):
        """Advance the target and draft caches on teacher-forced prompt tokens."""
        if not tokens or len(tokens) > self.runtime.manifest['metadata']['context_capacity']:
            raise RuntimeContractError('Qwen4 prompt length is outside the compiled context.')
        if any(type(token) is not int or not 0 <= token < self.vocab_size for token in tokens):
            raise RuntimeContractError('Qwen4 prompt token is outside the vocabulary.')
        with self.torch.cuda.stream(self.stream):
            self.buffers['token_budget'].fill_(1)
            for token in tokens:
                self.buffers['token_override'].fill_(token)
                self._execute()
            self.buffers['token_override'].fill_(-1)
        return self.emitted, self.count

    def capture(self):
        """Capture only the compiled round. All acceptance and cache repair are device kernels."""
        torch = self.torch
        self.stream.synchronize()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=self.stream):
            self._execute()
        graph.instantiate()
        self.graph = graph
        return self

    def step(self, *, budget=None, eager=False):
        """Enqueue a round and expose device output buffers on the replay stream."""
        total = self.steps + 1
        budget = total if budget is None else budget
        if type(budget) is not int or not 0 <= budget <= total:
            raise RuntimeContractError('Qwen4 delivery budget exceeds the compiled round width.')
        if not eager and self.graph is None:
            raise RuntimeContractError('Capture the Qwen4 speculative graph before replay.')
        with self.torch.cuda.stream(self.stream):
            self.buffers['token_budget'].fill_(budget)
            if eager:
                self._execute()
            else:
                self.graph.replay()
        return self.emitted, self.count
