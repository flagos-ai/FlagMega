# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Common construction rules for portable catalog entries."""

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.dialects.nvidia_sm90.ops.shared_layout import align_shared_workspaces


def _implementation(
    candidate_id: str,
    family: str,
    variant: str,
    parameters=None,
    *,
    contract=None,
    requires=(),
    facts=None,
    shared_workspaces=(),
    transfer_pipeline=None,
) -> TritonImplementation:
    facts = dict(facts or {})
    # The decode lookup addresses the table by (token_id, feature).  The
    # vocabulary axis is always broadcast -- a token id is a runtime value, so
    # an owner holding only some rows could not answer for the rest -- and the
    # feature axis is projected exactly onto the output's, so a chip-compact
    # table needs no Boxing: the renderer indexes it with the local feature
    # coordinate.  Pinning `weight` canonical here instead obliged every chip to
    # store the whole vocabulary.
    if (
        facts.get("host_tensor_descriptor")
        and (parameters or {}).get("descriptor_kind") != "table"
    ):
        # A single tensor map spans the canonical weight shape, so it needs a
        # canonical global base address. Make that requirement visible before
        # allocation. A descriptor table instead emits one map per resident
        # owner, so it addresses whatever storage the weight already has and
        # must not force every chip to hold the whole tensor.
        arguments = {
            "dense_matmul": ("rhs",),
            "dense_matmul_glu": ("gate_weight", "up_weight"),
        }.get(family)
        if arguments is not None:
            facts["canonical_global_arguments"] = arguments
    return TritonImplementation(
        candidate_id,
        family,
        variant,
        parameters or {},
        contract or {},
        requires,
        facts or {},
        align_shared_workspaces(shared_workspaces),
        transfer_pipeline,
    )
