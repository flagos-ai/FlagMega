# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Scoped observation of prefill router counts in the expert-offload slice."""

from contextlib import contextmanager
from contextvars import ContextVar

_ACTIVE = ContextVar("prefill_route_profile", default=None)


@contextmanager
def observe_prefill_routes(counts):
    """Accumulate route histograms into a device INT64 [layer, expert] tensor."""
    token = _ACTIVE.set(counts)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def route_launch_observer(launch, prefix, layer, snapshot):
    counts = _ACTIVE.get()
    if counts is None:
        return launch

    def observed(entry, **options):
        result = launch(entry, **options)
        if entry is prefix:
            # The prefix kernel complements the starts of active cold experts.
            starts = snapshot.where(snapshot >= 0, snapshot.bitwise_not())
            counts[layer].add_(starts.diff())
        return result

    return observed
