# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from tests.compiler_host import compiler_for_target

from dataclasses import replace
# Shared pytest fixtures for descriptor code generation tests.


from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.passes.distributed import DistributedCandidateProviderRegistry, build_search_graph, solve_search_graph
from flagmega.passes.distributed.materialize.materializer import distribution_selection_state
from flagmega.selection import override_plan


def _packed_norm_stats_pipeline_module(
    implementation: str,
    *,
    reduction_extent: int = 2048,
    output_extent: int = 2048,
    compiler: Compiler | None = None,
    output_policy: fm.SBPSplit | None = None,
    wide: bool = False,
    addend_cast_dtypes: tuple[str, ...] = (),
    projection_output_data_type: str = "bfloat16",
    owned_lhs: bool = False,
) -> fm.IRModule:

    class DenseResidualNorm(fm.Module):

        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            value = self.input(
                "value",
                fm.tensor_type("bfloat16", (1, reduction_extent)),
                id="value",
            )
            residual = self.input(
                "residual",
                fm.tensor_type("float32" if wide else "bfloat16", (1, output_extent)),
                id="residual",
            )
            weight = self.weight(
                "weight",
                fm.tensor_type("bfloat16", (output_extent, reduction_extent)),
                source="memory",
                key="weight",
                id="weight",
            )
            scale = self.weight(
                "scale",
                fm.tensor_type("bfloat16", (output_extent, )),
                source="memory",
                key="scale",
                id="scale",
            )
            bias = self.weight(
                "bias",
                fm.tensor_type("bfloat16", (output_extent, )),
                source="memory",
                key="bias",
                id="bias",
            )
            # The unmasked async copy needs an aligned, artifact-owned
            # source. A real producer materializes it in the workspace.
            lhs = fm.F.math.mul(value, value, name="owned_lhs") if owned_lhs else value
            projection = fm.F.math.matmul(
                lhs,
                weight,
                transpose_b=True,
                name="projection",
            )
            if wide:
                projection = fm.F.tensors.cast(projection, dtype="float32", name="wide_projection")
            combined = fm.F.math.add(projection, residual, name="combined")
            stats = fm.F.nn.norm_stats(
                combined,
                axis=-1,
                use_mean=False,
                name="stats",
            )
            normalized = fm.F.nn.norm_apply(
                combined,
                stats,
                scale,
                bias,
                axis=-1,
                epsilon=1e-6,
                use_mean=False,
                name="normalized",
            )
            self.function("main", (value, residual), (normalized, ))

    compiler = compiler or Compiler()
    source = DenseResidualNorm().build()
    if owned_lhs and output_policy is None:
        # These staging cases copy the full K row. Shard the fixture's 256
        # output vector groups over the default 8 x 16 block mesh.
        output_policy = fm.SBP.split_contiguous((0, 1), granularity=2)
    if output_policy is not None:
        from flagmega.passes.distributed.pass_driver import AutoDistributedPass

        distribution = compiler.compile(source, stop_after="distribute").module
        graph = AutoDistributedPass._build_graph(distribution, compiler.target)
        projection = next(bucket for bucket in graph.buckets
                          if distribution.node_map[bucket.node_id].op == "ftt.packed_matmul")
        projection_candidate = next(
            candidate for candidate in projection.candidates
            if candidate.return_type.partial is None and candidate.return_type.axis_policies == (fm.SBP.broadcast(),
                                                                                                 output_policy))
        combine = next(bucket for bucket in graph.buckets
                       if distribution.node_map[bucket.node_id].op == "ftt.add_norm_stats")
        combine_candidate = next(candidate for candidate in combine.candidates
                                 if candidate.input_types == (projection_candidate.return_type,
                                                              projection_candidate.return_type))
        result = solve_search_graph(
            graph, fixed_selections={
                projection.node_id: projection_candidate.id,
                combine.node_id: combine_candidate.id,
            })
        _, records = distribution_selection_state(result, policy=compiler.target.distribution_policy.identity)
        source = compiler.run_stage(
            distribution, "distribute",
            plan=override_plan(distribution, tuple((r.point_id, r.candidate_id) for r in records))).module
    proposed = compiler.compile(source, stop_after="fuse-regions").module
    if addend_cast_dtypes or wide:
        # Build the explicit epilogue contract for kernel-unit coverage. Graph
        # discovery/private-use legality is exercised in the rewrite tests.
        proposed = fm.verify_module(
            replace(
                proposed, nodes=tuple(
                    replace(
                        node, attrs=fm.get_definition(node.op).
                        normalize_attrs({
                            **node.attrs, "addend_cast_dtypes": addend_cast_dtypes, "output_data_type":
                            projection_output_data_type
                        })) if node.op == "ftt.matmul_norm_stats" else node for node in proposed.nodes)))
    point = next(value for value in proposed.selection_points
                 if implementation in {candidate.id
                                       for candidate in value.candidates})
    selected = compiler.run_stage(
        proposed,
        "lower-tir",
        plan=override_plan(proposed, ((point.id, implementation), )),
    ).module
    return compiler.compile(selected).module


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
