# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qualify optimization artifacts against static hygiene (via lint) and portable compilation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flagmega.lint.core.sources import SOURCE_DIRECTORY, find_repo_root
from flagmega.lint.rules.arch.generalization import (
    FROZEN_VARIANT_TEMPLATE_PATHS as FROZEN_VARIANT_TEMPLATE_PATHS,
)
from flagmega.lint.rules.arch.generalization import (
    FROZEN_WIRE_SCHEMA_LITERALS as FROZEN_WIRE_SCHEMA_LITERALS,
)
from flagmega.lint.rules.arch.generalization import scan_source_hygiene as scan_source_hygiene

GENERALIZATION_GATE_SCHEMA = "flagmega.optimize.generalization-gate/v1"


def _projection_module(shape):
    from flagmega import ir

    m, n, k = shape

    class Projection(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("bfloat16", (m, k)))
            weights = self.input("weights", ir.tensor_type("bfloat16", (n, k)))
            y = ir.F.math.matmul(x, weights, transpose_b=True, reduction_order="relaxed", name="projection")
            self.function("main", (x, weights), (y,))

    return Projection(dialect="high_level", stage="imported", entry="main").build()


def verify_heterogeneous_topology_compilation() -> dict[str, Any]:
    """Compile the same synthetic projection and its perturbed shape on each ISA."""
    from flagmega import CompileOptions, Compiler, verify_module
    from flagmega.compiler.targets import (
        ASCEND_910B_20AIC,
        ASCEND_910C_24AIC,
        H800_SXM_132SM,
        RTX_5060TI_36SM,
        RTX_5090_170SM,
        Ascend910Target,
        NvidiaSm90Target,
        NvidiaSm120Target,
    )
    from flagmega.errors import FlagMegaError, IRVerificationError

    targets = (
        (NvidiaSm120Target(topology=RTX_5060TI_36SM), (1,), 36),
        (NvidiaSm90Target(topology=H800_SXM_132SM), (8, 16), 132),
        (NvidiaSm120Target(topology=RTX_5090_170SM), (1,), 170),
        (Ascend910Target(topology=ASCEND_910C_24AIC), (1,), 24),
        (Ascend910Target(topology=ASCEND_910B_20AIC), (1,), 20),
    )
    profiles = []
    for target, expected_grid, expected_count in targets:
        grid = target.options.placements[0].hierarchy
        count = target.machine.distributed_operation_cost_model().physical_sm_count
        profiles.append({
            "target": target.name, "topology": target.machine.topology.profile_id,
            "placement": list(grid), "physical_sm_count": count,
            "ok": (grid, count) == (expected_grid, expected_count),
        })
    cases = []
    for target, _, _ in targets:
        for shape in ((1, 256, 512), (1, 384, 768)):
            compiler = Compiler(CompileOptions(
                target=target.name, topology=target.machine.topology.profile_id, codegen_backend="triton",
            ))
            case: dict[str, Any] = {
                "target": target.name, "topology": target.machine.topology.profile_id, "shape": list(shape),
            }
            try:
                if (compiler.target.machine.topology != target.machine.topology
                        or compiler.target.options.placements != target.options.placements
                        or type(compiler.target.capability) is not type(target.capability)):
                    raise IRVerificationError("The compiler did not select the expected ISA and device topology.")
                module = compiler.compile(
                    _projection_module(shape), stop_after="schedule-kernels", expose_candidates=False,
                ).module
                verify_module(module, expected_stage="schedule-kernels", expected_dialect="semantic_tir")
                compiler.target.verify_ir(module)
                case.update(ok=True, stage=module.stage, dialect=module.dialect)
            except FlagMegaError as error:
                case.update(ok=False, error=str(error))
            cases.append(case)
    return {"ok": all(item["ok"] for item in (*profiles, *cases)), "profiles": profiles, "cases": cases}


def evaluate_generalization_gate(repo_root: Path | None = None) -> dict[str, Any]:
    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    if not (root / SOURCE_DIRECTORY).is_dir():
        root = Path(__file__).resolve().parents[4]
    hygiene = scan_source_hygiene(root)
    heterogeneous = verify_heterogeneous_topology_compilation()
    ok = hygiene["ok"] and heterogeneous["ok"]
    passed = sum(case["ok"] for case in heterogeneous["cases"])
    profiles = sum(profile["ok"] for profile in heterogeneous["profiles"])
    summary = (f"{len(hygiene['violations'])} source hygiene violation(s), "
               f"{passed}/{len(heterogeneous['cases'])} compiler cases, "
               f"{profiles}/{len(heterogeneous['profiles'])} topology checks passed")
    if hygiene.get("error"):
        summary = f"{hygiene['error']} {summary}"
    return {"schema": GENERALIZATION_GATE_SCHEMA, "ok": ok, "hygiene": hygiene,
            "heterogeneous_compile": heterogeneous, "summary": summary}
