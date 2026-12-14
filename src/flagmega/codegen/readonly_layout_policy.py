# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit opt-in policies for readonly runtime byte layouts."""

from dataclasses import dataclass

from flagmega.errors import CodegenError


@dataclass(frozen=True)
class ReadonlyLayoutPolicy:
    """Select a proved device layout without changing canonical artifact bytes."""

    kind: str = "owner_major_k_walk"
    families: tuple[str, ...] | None = None

    def __post_init__(self):
        families = {
            "owner_major_k_walk": ("dense_matmul_glu",),
            "metax_ggml_soa_v1": ("ggml_matvec", "ggml_routed_matvec"),
        }.get(self.kind)
        if families is None or (self.families is not None and self.families != families):
            raise CodegenError("Unsupported readonly device layout policy or consumer families.")
        object.__setattr__(self, "families", families)

    def to_data(self):
        return {"schema": "flagmega.readonly-layout-policy/v1", "kind": self.kind,
                "families": list(self.families)}


def validate_option(policy, *, target, codegen_backend, emit_executable):
    required = {
        "owner_major_k_walk": ("nvidia-sm90", "triton"),
        "metax_ggml_soa_v1": ("metax-c550", "triton-tle"),
    }
    if (not emit_executable or not isinstance(policy, ReadonlyLayoutPolicy)
            or required[policy.kind] != (target, codegen_backend)):
        raise CodegenError("Readonly layout policy is incompatible with the executable target or backend.")


__all__ = ["ReadonlyLayoutPolicy"]
