# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from tests.compiler_host import compiler_for_target

from dataclasses import replace
# Shared pytest fixtures for descriptor code generation tests.


from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.compiler.core.passes.distributed import DistributedCandidateProviderRegistry, build_search_graph, solve_search_graph
from flagmega.compiler.core.passes.distributed.materialize.materializer import distribution_selection_state
from flagmega.compiler.core.selection import override_plan


def _packed_qkv_mma_pipeline_module(
        implementation: str = ("tir.qkv_parallel_linear.packed_partial_mma_smem_pipeline"),
        *,
        output_partition: bool = False,
        target=None,
        projection_widths=(2048, 1024, 1024),
        num_kv_heads=8,
        input_extent=2048,
) -> fm.IRModule:

    class PackedQKV(fm.Module):

        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            value = self.input(
                "value",
                fm.tensor_type("bfloat16", (1, input_extent)),
                id="value",
            )
            q_weight = self.weight(
                "q_weight",
                fm.tensor_type("bfloat16", (input_extent, projection_widths[0])),
                source="memory",
                key="q_weight",
                id="q_weight",
            )
            k_weight = self.weight(
                "k_weight",
                fm.tensor_type("bfloat16", (input_extent, projection_widths[1])),
                source="memory",
                key="k_weight",
                id="k_weight",
            )
            v_weight = self.weight(
                "v_weight",
                fm.tensor_type("bfloat16", (input_extent, projection_widths[2])),
                source="memory",
                key="v_weight",
                id="v_weight",
            )
            none = fm.F.builtin.none(name="none")
            qkv = fm.F.nn.qkv_parallel_linear(
                value,
                q_weight,
                k_weight,
                v_weight,
                none,
                none,
                none,
                none,
                none,
                none,
                none,
                none,
                none,
                num_heads=16,
                num_kv_heads=num_kv_heads,
                output_data_type="bfloat16",
                name="qkv",
            )
            q, k, v = fm.F.tensors.get_items(qkv, 0, 1, 2, name_prefix="qkv")
            self.function("main", (value, ), (q, k, v))

    # This fixture exercises the split-K physical contract.  Q/K/V are direct
    # program outputs in this deliberately small graph, so AutoDistribution's
    # correct default is an output split rather than the split-K layout used by
    # the decoder layer.  Select split-K explicitly and let CP-SAT recompute
    # every coupled structural choice; depending on an unrelated default here
    # made this codegen UT change shape when distribution costs evolved.
    compiler = Compiler()
    if target is not None:
        compiler = compiler_for_target(target, compiler.options)
    distribution_proposal = compiler.compile(PackedQKV().build(), stop_after="distribute").module
    qkv_point = next(value for value in distribution_proposal.selection_points
                     if value.id == "distribution.qkv.packed_projection")
    split_k_candidate = next(
        candidate.id
        for candidate in qkv_point.candidates
        if (".out_tuple_d_b_s_bc_h0_1_b2__d_b_s_bc_h0_1_b1__d_b_s_bc_h0_1_b1" in
            candidate.id if output_partition else candidate.parameters["reason"] == "packed-qkv-output-K-sbp-partial"
            and ".out_tuple_d_b_s_bc_h1_b8_partial_p_sum_h0" in candidate.id))
    registry = DistributedCandidateProviderRegistry()
    compiler.target.register_auto_distributed_candidate_providers(registry)
    graph = build_search_graph(
        distribution_proposal,
        compiler.target.distributed_placements(distribution_proposal)[0],
        registry,
        compiler.target.distributed_reshard_realization_policy(),
        compiler.target.distributed_reshard_cost_model(),
        compiler.target.distributed_operation_cost_model(),
    )
    result = solve_search_graph(
        graph,
        fixed_selections={"qkv.packed_projection": split_k_candidate},
    )
    _, records = distribution_selection_state(
        result,
        policy=compiler.target.distribution_policy.identity,
    )
    distributed = compiler.run_stage(
        distribution_proposal,
        "distribute",
        plan=override_plan(
            distribution_proposal,
            tuple((record.point_id, record.candidate_id) for record in records),
        ),
    ).module
    proposed = compiler.compile(distributed, stop_after="schedule-kernels").module
    eligible = tuple(value for value in proposed.selection_points
                     if implementation in {candidate.id
                                           for candidate in value.candidates})
    assert eligible, tuple(
        (value.id, tuple(candidate.id for candidate in value.candidates)) for value in proposed.selection_points)
    point = eligible[0]
    selected = compiler.run_stage(
        proposed,
        "schedule-kernels",
        plan=override_plan(proposed, ((point.id, implementation), )),
    ).module
    return compiler.compile(selected).module
