# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Search dump."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from flagmega.compiler.core.diagnostics import DumpFlags, DumpScope
from flagmega.compiler.core.passes.distributed.cost.publication_cost import shared_publication
from flagmega.compiler.core.passes.distributed.materialize.reshard import DistributedReshardPlan
from flagmega.compiler.core.passes.distributed.search.candidates import DistributedCandidate
from flagmega.compiler.core.passes.distributed.search.reshard_sites import _realized_reshard_plan_cost
from flagmega.ir import DistributedType, IRType, TupleType

if TYPE_CHECKING:
    from flagmega.compiler.core.passes.distributed.search.problem import SearchGraph, SearchResult


def graph_dot(
    graph: SearchGraph,
    selected: Mapping[str, DistributedCandidate] | None = None,
    selected_reshards: Mapping[tuple[str, str, int], DistributedReshardPlan] | None = None,
) -> str:
    lines = ["digraph AutoDistributed {", "  rankdir=LR;"]
    for bucket in graph.buckets:
        lines.append(f'  subgraph "cluster_{_dot(bucket.node_id)}" {{')
        lines.append(f'    label="{_dot(bucket.node_id)}";')
        for index, candidate in enumerate(bucket.candidates):
            picked = selected is not None and selected.get(bucket.node_id) == candidate
            if selected is not None and not picked:
                continue
            color = "green" if picked else "black"
            target = "" if candidate.target_op is None else f"\\ntarget={candidate.target_op}"
            label = (
                f"{candidate.id}\\n{_type_text(candidate.return_type)}"
                f"{target}\\ncost={candidate.operation_cost}"
                f" x{graph.invocation_counts.get(bucket.node_id, 1)}"
                f"\\nmodel={candidate.objective_kind}:{candidate.objective_model}"
            )
            lines.append(f'    "{_dot(bucket.node_id)}_{index}" [label="{_dot(label)}", color={color}];')
        lines.append("  }")
    bucket_map = graph.bucket_map
    for node in graph.module.nodes:
        for input_index, producer_id in enumerate(node.inputs):
            for producer_index, producer in enumerate(bucket_map[producer_id].candidates):
                if selected is not None and selected.get(producer_id) != producer:
                    continue
                for consumer_index, candidate in enumerate(bucket_map[node.id].candidates):
                    if selected is not None and selected.get(node.id) != candidate:
                        continue
                    if (
                        bucket_map[producer_id].candidates[producer_index].return_type
                        == candidate.input_types[input_index]
                    ):
                        lines.append(
                            f'  "{_dot(producer_id)}_{producer_index}" -> '
                            f'"{_dot(node.id)}_{consumer_index}" [label="arg{input_index}"];')
    output_nodes: set[str] = set()
    for site in graph.reshard_sites:
        if selected is not None and (
            selected.get(site.producer_id) != bucket_map[site.producer_id].candidates[site.producer_index]
            or (site.consumer_index is not None
                and selected.get(site.consumer_id) != bucket_map[site.consumer_id].candidates[site.consumer_index])
        ):
            continue
        if site.consumer_index is None and site.consumer_id not in output_nodes:
            output_nodes.add(site.consumer_id)
            lines.append(f'  "{_dot(site.consumer_id)}" [shape=box, label="{_dot(site.consumer_id)}"];')
        for plan_index, plan in enumerate(site.plans):
            picked = (
                selected_reshards is not None
                and selected_reshards.get(site.key) == plan
                and selected is not None
                and selected.get(site.producer_id) == bucket_map[site.producer_id].candidates[site.producer_index]
                and (
                    site.consumer_index is None
                    or selected.get(site.consumer_id) == bucket_map[site.consumer_id].candidates[site.consumer_index]
                )
            )
            if selected is not None and not picked:
                continue
            color = "green" if picked else "gray"
            plan_node = f"reshard_{site.id}_{plan_index}"
            source_type = bucket_map[site.producer_id].candidates[site.producer_index].return_type
            label = (
                f"reshard {site.usage}\\n{_plan_text(plan)}\\n"
                f"standalone_cost={_realized_reshard_plan_cost(graph, site, source_type, plan)}"
                f" x{site.invocation_count}"
            )
            shared = shared_publication(graph, site, plan)
            if shared is not None:
                label += f"\\nshared_publication={shared[0][0]} cost={shared[1]}"
            lines.append(f'  "{_dot(plan_node)}" [shape=diamond, label="{_dot(label)}", color={color}];')
            lines.append(
                f'  "{_dot(site.producer_id)}_{site.producer_index}" -> "{_dot(plan_node)}";')
            consumer_node = (
                site.consumer_id
                if site.consumer_index is None
                else f"{site.consumer_id}_{site.consumer_index}"
            )
            lines.append(
                f'  "{_dot(plan_node)}" -> "{_dot(consumer_node)}" [label="arg{site.input_index}"];')
    lines.append("}")
    return "\n".join(lines) + "\n"


def _dump_search(result: SearchResult) -> None:
    dumper = DumpScope.current()
    enabled = dumper.is_enabled(DumpFlags.COMPILE) or dumper.is_enabled(DumpFlags.EGRAPH_COST)
    if not enabled or dumper.directory is None:
        return
    category = (
        DumpFlags.EGRAPH_COST
        if dumper.is_enabled(DumpFlags.EGRAPH_COST)
        else DumpFlags.COMPILE
    )
    source_hash = result.graph.module.semantic_hash
    with dumper.open_artifact(
        "DistributedSearchGraph.dot", category=category,
        kind="distributed-search-dot", producer="AutoDistributed",
        source_semantic_hash=source_hash, encoding="utf-8",
    ) as stream:
        stream.write(graph_dot(result.graph))
    with dumper.open_artifact(
        "Costs/Solve.txt", category=category,
        kind="solver-log", producer="AutoDistributed",
        source_semantic_hash=source_hash, encoding="utf-8",
    ) as stream:
        stream.write(f"Status : {result.status}\n")
        stream.write(f"Objective : {result.objective}\n")
        stream.write(f"Buckets : {len(result.graph.buckets)}\n")
        stream.write(f"Candidates : {sum(len(bucket.candidates) for bucket in result.graph.buckets)}\n")
        stream.write(f"Reshard sites : {len(result.graph.reshard_sites)}\n")
        stream.write(f"Reshard programs : {sum(len(site.plans) for site in result.graph.reshard_sites)}\n")
    with dumper.open_artifact(
        "Costs/Pick.dot", category=category,
        kind="distributed-pick-dot", producer="AutoDistributed",
        source_semantic_hash=source_hash, encoding="utf-8",
    ) as stream:
        stream.write(graph_dot(result.graph, result.selected, result.selected_reshards))
    with dumper.open_artifact(
        "Costs/Pick.txt", category=category,
        kind="selection-report", producer="AutoDistributed",
        source_semantic_hash=source_hash, encoding="utf-8",
    ) as stream:
        for bucket in result.graph.buckets:
            picked = result.selected[bucket.node_id]
            stream.write(
                f"{bucket.node_id}: {picked.id} type={_type_text(picked.return_type)} "
                f"target={picked.target_op or result.graph.module.node_map[bucket.node_id].op} "
                f"cost={picked.operation_cost} objective={picked.objective_kind}:"
                f"{picked.objective_model} reason={picked.reason} "
                f"evidence={picked.objective_evidence} "
                f"invocations={result.graph.invocation_counts.get(bucket.node_id, 1)}\n")
        stream.write("Realized fusions (replace member operation costs):\n")
        for fusion in result.fusions:
            members = ",".join(node_id for node_id, _ in fusion.members)
            stream.write(f"  {members} -> {fusion.operation}: cost={fusion.operation_cost} "
                         f"standalone_cost={fusion.standalone_cost} invocations={fusion.invocation_count}\n")
        stream.write("Reshards:\n")
        selected_sites = {
            site.key: site
            for site in result.graph.reshard_sites
            if result.selected[site.producer_id]
            == result.graph.bucket_map[site.producer_id].candidates[site.producer_index]
            and (
                site.consumer_index is None
                or result.selected[site.consumer_id]
                == result.graph.bucket_map[site.consumer_id].candidates[site.consumer_index]
            )
        }
        publications = {}
        for (producer_id, consumer_id, input_index), plan in sorted(result.selected_reshards.items()):
            site = selected_sites[(producer_id, consumer_id, input_index)]
            cost = _realized_reshard_plan_cost(result.graph, site, result.selected[producer_id].return_type, plan)
            shared = shared_publication(result.graph, site, plan)
            publication = ""
            if shared is not None:
                cost -= shared[1]
                publications[shared[0]] = publications.get(shared[0], 0) + 1
                publication = f" publication={shared[0][0]}"
            stream.write(
                f"  {producer_id} -> {consumer_id}[{input_index}]: "
                f"{_plan_text(plan)} edge_cost={cost} invocations={site.invocation_count}{publication}\n")
        stream.write("Shared publications (charged once per invocation):\n")
        for (origin, invocations, cost), edges in sorted(publications.items()):
            stream.write(f"  {origin}: cost={cost} invocations={invocations} edges={edges}\n")


def _plan_text(plan: DistributedReshardPlan) -> str:
    return " -> ".join(_type_text(step) for step in plan.step_types)


def _type_text(value: IRType) -> str:
    if isinstance(value, DistributedType):
        return f"Dist({','.join(str(item) for item in value.axis_policies)};{value.placement})"
    if isinstance(value, TupleType):
        return "(" + ",".join(_type_text(field) for field in value.fields) + ")"
    return type(value).__name__


def _dot(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
