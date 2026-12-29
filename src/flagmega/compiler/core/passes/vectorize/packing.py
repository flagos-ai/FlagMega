# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Layout selection hook for targets using explicit storage layouts."""


class FttPackingPolicy:
    def __init__(self, *, vector_bytes: int, k_pack: int):
        if vector_bytes <= 0 or k_pack <= 0:
            raise ValueError("FTT packing geometry must contain positive integers.")
        self.vector_bytes = vector_bytes
        self.k_pack = k_pack

    @property
    def identity(self):
        return f"pyftt-auto-packing/v3(vector_bytes={self.vector_bytes},k_pack={self.k_pack})"

    def candidate_points(self, module, **options):
        return ()

    def propose(self, module, target):
        return target.add_default_selections(
            module, self.candidate_points(module, target=target),
            "Select an explicit storage layout.", policy_version=self.identity,
        )

    def apply(self, module, target):
        return module
