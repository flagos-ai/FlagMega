# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


from dataclasses import replace
# Shared pytest fixtures for descriptor code generation tests.


from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.passes.distributed import solve_search_graph
from flagmega.passes.distributed.materialize.materializer import distribution_selection_state
from flagmega.selection import override_plan


def _two_call_descriptor_module(*, transpose_b: bool = False, program_dag: bool = False) -> fm.IRModule:
    # This fixture exercises the logical DenseMatMul descriptor contract.
    # Start at its typed resume boundary; AutoPacking selects another layout.
    builder = fm.IRBuilder(dialect="high_level", stage="distribute")
    value_type = fm.tensor_type("bfloat16", (1, 128))
    weight_type = fm.tensor_type("bfloat16", (128, 128))

    worker_value = builder.var("worker_value", value_type, id="worker_value")
    worker_weight = builder.var("worker_weight", weight_type, id="worker_weight")
    projection = builder.call(
        "math.matmul",
        (worker_value, worker_weight),
        value_type,
        id="projection",
        attrs={"transpose_a": False, "transpose_b": transpose_b},
        metadata={
            "selected_vectorization": "vectorization.matmul.n", "selected_vector_axes": (1, ), "selected_vector_lanes":
            (8, )
        },
    )
    builder.function(
        "worker",
        (worker_value, worker_weight),
        (projection, ),
        attrs={"calling_convention": "device", "noinline": True, "reusable": True},
    )

    value = builder.var("value", value_type, id="value")
    first_weight = builder.var("first_weight", weight_type, id="first_weight")
    second_weight = builder.var("second_weight", weight_type, id="second_weight")
    first = builder.call(
        "builtin.call",
        (value, first_weight),
        value_type,
        id="first",
        attrs={"callee": "worker"},
    )
    second = builder.call(
        "builtin.call",
        (first, second_weight),
        value_type,
        id="second",
        attrs={"callee": "worker"},
    )
    builder.function("main", (value, first_weight, second_weight), (second, ))

    compiler = Compiler()
    proposed_tir = compiler.compile(builder.build(entry="main"), stop_after="fuse-regions").module
    projection_point = next(point for point in proposed_tir.selection_points
                            if point.kind == "tir" and point.owner == projection.id)
    selected_tir = compiler.run_stage(
        proposed_tir,
        "lower-tir",
        plan=override_plan(
            proposed_tir,
            ((projection_point.id, "tir.dense_matmul.tensor_descriptor_gemv"), ),
        ),
    ).module
    if program_dag:
        from flagmega.passes import FunctionalPass, PassManager
        from flagmega.passes.functions import function_nodes

        selected_tir = compiler.compile(selected_tir, stop_after="schedule-kernels", expose_candidates=False).module
        calls = [
            n.id
            for n in function_nodes(selected_tir, selected_tir.function_map[selected_tir.entry])
            if n.op in {"tir.call", "builtin.call", "tir.kernel"}
        ]
        symbols = {
            name: "program_" + name if name in {"first", "second"} else f"program_adapter_{index}"
            for index, name in enumerate(calls)
        }
        programs = tuple(
            dict(symbol=symbols[name], calls=(name, ), num_warps=4, depends_on=(symbols[calls[index -
                                                                                              1]], ) if index else ())
            for index, name in enumerate(calls))
        selected_tir = PassManager().add(
            FunctionalPass("TestDescriptorPrograms",
                           lambda m: replace(m, metadata={**m.metadata, "kernel_program_partition": programs}))).run(
                               selected_tir).module
    return compiler.compile(selected_tir).module


def _packed_descriptor_pipeline_module(
    implementation: str = ("tir.dense_matmul.packed_tensor_descriptor_smem_pipeline_gemv"),
    *,
    k: int = 2048,
    n: int = 2048,
    reduction_order: str = "relaxed",
    output_policy: fm.SBPSplit | None = None,
    compiler: Compiler | None = None,
) -> fm.IRModule:

    class DenseProjection(fm.Module):

        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            value = self.input(
                "value",
                fm.tensor_type("bfloat16", (1, k)),
                id="value",
            )
            weight = self.weight(
                "weight",
                fm.tensor_type("bfloat16", (n, k)),
                source="memory",
                key="weight",
                id="weight",
            )
            projection = fm.F.math.matmul(
                value,
                weight,
                transpose_b=True,
                reduction_order=reduction_order,
                name="projection",
            )
            self.function("main", (value, ), (projection, ))

    compiler = compiler or Compiler()
    source = DenseProjection().build()
    if output_policy is not None:
        from flagmega.passes.distributed.pass_driver import AutoDistributedPass

        distribution = compiler.compile(source, stop_after="distribute").module
        graph = AutoDistributedPass._build_graph(distribution, compiler.target)
        projection = next(bucket for bucket in graph.buckets
                          if distribution.node_map[bucket.node_id].op == "ftt.packed_matmul")
        candidate = next(
            candidate for candidate in projection.candidates
            if candidate.return_type.partial is None and candidate.return_type.axis_policies == (fm.SBP.broadcast(),
                                                                                                 output_policy))
        result = solve_search_graph(graph, fixed_selections={projection.node_id: candidate.id})
        _, records = distribution_selection_state(result, policy=compiler.target.distribution_policy.identity)
        source = compiler.run_stage(
            distribution, "distribute",
            plan=override_plan(distribution, tuple((r.point_id, r.candidate_id) for r in records))).module
    proposed = compiler.compile(source, stop_after="fuse-regions").module
    point = next(value for value in proposed.selection_points if value.id == "tir.projection.vectorized.compute")
    assert implementation in {candidate.id for candidate in point.candidates}
    selected = compiler.run_stage(
        proposed,
        "lower-tir",
        plan=override_plan(proposed, ((point.id, implementation), )),
    ).module
    return compiler.compile(selected).module


def _packed_glu_descriptor_pipeline_module(
    implementation: str = ("tir.dense_matmul_glu."
                           "packed_tensor_descriptor_smem_pipeline_full_lhs_gemv"),
    *,
    reduction_extent: int = 2048,
    output_extent: int = 2048,
    compiler: Compiler | None = None,
    round_activation: bool = True,
) -> fm.IRModule:

    class DenseGlu(fm.Module):

        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            value = self.input(
                "value",
                fm.tensor_type("bfloat16", (1, reduction_extent)),
                id="value",
            )
            gate = self.weight(
                "gate",
                fm.tensor_type("bfloat16", (output_extent, reduction_extent)),
                source="memory",
                key="gate",
                id="gate",
            )
            up = self.weight(
                "up",
                fm.tensor_type("bfloat16", (output_extent, reduction_extent)),
                source="memory",
                key="up",
                id="up",
            )
            output = fm.F.nn.dense_matmul_glu(
                value,
                gate,
                up,
                activation="silu",
                round_activation=round_activation,
                name="glu",
            )
            self.function("main", (value, ), (output, ))

    compiler = compiler or Compiler()
    proposed = compiler.compile(DenseGlu().build(), stop_after="fuse-regions").module
    eligible = tuple(value for value in proposed.selection_points
                     if implementation in {candidate.id
                                           for candidate in value.candidates})
    assert eligible, tuple(
        (value.id, tuple(candidate.id for candidate in value.candidates)) for value in proposed.selection_points)
    point = eligible[0]
    selected = compiler.run_stage(
        proposed,
        "lower-tir",
        plan=override_plan(proposed, ((point.id, implementation), )),
    ).module
    return compiler.compile(selected).module
