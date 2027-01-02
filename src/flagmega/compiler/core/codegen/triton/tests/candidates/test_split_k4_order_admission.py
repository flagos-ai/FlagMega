# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A partial-order implementation cannot satisfy an implicit or full-K order."""

from types import SimpleNamespace

import pytest

from flagmega.compiler.ops.matmul.codegen.triton.select import _supports_reduction_order

ORDER = "split_k4_k32_mma_k16_pairtree"


def implementation(kind):
    facts, parameters, contract = {}, {}, {}
    if kind in {"old", "fixed"}:
        facts["ordered_mma_accumulation"] = True
    if kind == "fixed":
        contract["required_reduction_order"] = "mma_k16"
    if kind in {"new", "mixed", "missing_mode"}:
        facts["split_k4_ordered_mma_accumulation"] = True
        if kind != "missing_mode":
            parameters["accumulation_mode"] = "split_k4_mma"
        if kind == "mixed":
            facts["ordered_mma_accumulation"] = True
    if kind == "missing_fact":
        parameters["accumulation_mode"] = "split_k4_mma"
    return SimpleNamespace(facts=facts, parameters=parameters, contract=contract)


@pytest.mark.parametrize("kind", ["simt", "old", "fixed", "new", "mixed", "missing_mode", "missing_fact"])
@pytest.mark.parametrize("order", [None, "relaxed", "mma_k16", ORDER, "unknown"])
def test_order_and_implementation_match_both_directions(kind, order):
    attrs = {} if order is None else {"reduction_order": order}
    expected = (kind in {"simt", "old"} and order in {None, "relaxed"}
                or kind in {"old", "fixed"} and order == "mma_k16"
                or kind == "new" and order == ORDER)
    assert _supports_reduction_order(implementation(kind), attrs) is expected


def test_full_k_order_still_rejects_accumulation_splits():
    old = implementation("old")
    old.parameters["accumulation_splits"] = 2
    assert not _supports_reduction_order(old, {"reduction_order": "mma_k16"})
