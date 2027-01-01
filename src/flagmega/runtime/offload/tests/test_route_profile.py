# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

from flagmega.runtime.offload.route_profile import observe_prefill_routes, route_launch_observer


def test_route_observation_counts_cold_and_resident_experts():
    prefix = object()
    snapshot = torch.empty(5, dtype=torch.int32)
    counts = torch.zeros((2, 4), dtype=torch.int64)

    def launch(entry, **options):
        if entry is prefix:
            snapshot.copy_(torch.tensor([0, ~2, 3, ~3, 8], dtype=torch.int32))
        return options

    assert route_launch_observer(launch, prefix, 1, snapshot) is launch
    with observe_prefill_routes(counts):
        observed = route_launch_observer(launch, prefix, 1, snapshot)
        assert observed(0, cold_count=1) == {"cold_count": 1}
        observed(prefix)
        observed(prefix)
    assert counts.tolist() == [[0, 0, 0, 0], [4, 2, 0, 10]]
    assert route_launch_observer(launch, prefix, 1, snapshot) is launch
