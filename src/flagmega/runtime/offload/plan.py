# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select staged launches and partition host slots into transfer batches."""

import os
from contextlib import suppress

STAGE_SLOTS = 8

MAX_STAGE_SLOTS = 32

QUANTIZE_STRIPES = 8

LOOKAHEAD_TOKEN_THRESHOLD = 4096

PREFILL_ADMIT_MAX_TOKENS = 512

COPY_AHEAD_MIN_TOKENS = 256

COPY_AHEAD_EXPERTS = 16

MAX_SPARSE_ADMIT_PER_LAYER = 24

def cold_stage_enabled():
    return os.environ.get("FLAGMEGA_DISABLE_ASYNC_COLD_STAGE") != "1"

def _pack_chunks(active, experts, stage_slots=STAGE_SLOTS):
    for begin in range(0, len(active), stage_slots):
        chunk = active[begin:begin + stage_slots]
        slots = [-1] * experts
        for slot, (expert, _) in enumerate(chunk):
            slots[expert] = slot
        yield [source for _, source in chunk], slots + [expert for expert, _ in chunk]

def lookahead_threshold():
    with suppress(ValueError):
        value = int(os.environ.get("FLAGMEGA_PREFILL_LOOKAHEAD_THRESHOLD", str(LOOKAHEAD_TOKEN_THRESHOLD)))
        if value > 0:
            return value
    return LOOKAHEAD_TOKEN_THRESHOLD

def prefill_final_clock_admit(prompt_tokens):
    return prompt_tokens >= 4096 and os.environ.get("FLAGMEGA_PREFILL_FINAL_CLOCK_ADMIT", "0") == "1"

def _admit_token_limit():
    limit = PREFILL_ADMIT_MAX_TOKENS
    with suppress(ValueError):
        limit = int(os.environ.get("FLAGMEGA_PREFILL_ADMIT_MAX_TOKENS", str(limit)))
    return limit

def prefill_expert_admit(tokens):
    return (os.environ.get("FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT") != "1"
            and (tokens is None or tokens < _admit_token_limit()))

def _active_cold(snapshot, sources):
    # A negative prefix entry complements the start of a cold expert.
    for expert, source in sources.items():
        start = snapshot[expert]
        end = snapshot[expert + 1]
        end = ~end if end < 0 else end
        if start < 0 and end > ~start:
            yield expert, source, ~start, end

def cold_chunks(snapshot, sources, experts, *, stage_slots=STAGE_SLOTS):
    active = [(expert, source) for expert, source, _, _ in _active_cold(snapshot, sources)]
    yield from _pack_chunks(active, experts, stage_slots)

def dense_cold_chunks(sources, experts, resident_offsets=None, *, stage_slots=STAGE_SLOTS):
    """Partition all currently cold experts into fixed stage_slots batches."""
    active = [
        (expert, source) for expert, source in sources.items()
        if resident_offsets is None or resident_offsets[2 * expert] < 0
    ]
    yield from _pack_chunks(active, experts, stage_slots)

def _cold_stage_marker(kernel, spec):
    marker = getattr(kernel, "flagmega_cold_stage", None)
    if marker is None or not isinstance(marker[1], str):
        return marker
    phase, argument, experts, resident, cold = marker
    bindings = spec.get("argument_bindings", ())
    if argument not in kernel.arg_names or len(bindings) != len(kernel.arg_names):
        return None
    binding = bindings[kernel.arg_names.index(argument)]
    if binding.get("kind") != "immediate" or type(binding.get("value")) is not int:
        return None
    return phase, binding["value"], experts, resident, cold

def cold_stage_groups(kernels, specs, sources, experts):
    """Identify isolated grouped launches and their source-bound alternatives."""
    def phase_at(index):
        return _cold_stage_marker(kernels[index], specs[index]) if index < len(kernels) else None

    groups = {}
    for index, kernel in enumerate(kernels):
        marker = _cold_stage_marker(kernel, specs[index])
        if marker is None or marker[0] != 1:
            continue
        _, layer, count, prefix, _ = marker
        if count != experts or not 0 <= layer < len(sources) or not sources[layer]:
            continue
        end = index + 3
        phases = []
        while (gate := phase_at(end)) and gate[:3] == (4, layer, count):
            phases.append(gate)
            end += 1
            quantize = phase_at(end)
            if not quantize or quantize[:3] != (5, layer, count):
                break
            phases.append(quantize)
            end += 1
        down = phase_at(end)
        if not phases or not down or down[:3] != (6, layer, count):
            continue
        phases.append(down)
        end += 1
        invocation = specs[index:end]
        if (end < len(kernels)
                and specs[end].get("calls") == invocation[0].get("calls")
                and specs[end].get("call_path") == invocation[0].get("call_path")):
            invocation = specs[index:end + 1]
        if any(spec.get("calls") != invocation[0].get("calls")
               or spec.get("call_path") != invocation[0].get("call_path")
               or spec.get("requires_grid_wide_sync")
               or spec.get("stream_index", 0) or spec.get("fork_gather") or spec.get("join_gather")
               for spec in invocation):
            continue
        groups[index] = (layer, prefix, tuple(phases))
    return groups
