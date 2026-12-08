"""Scoped multirow schedules; renderers own parameters and contracts.

MTP_PROJECTION_CONFIG optionally names a JSON sweep configuration. Each shape
maps to {config: [warps, distance, registers, grid], columns: n}, "stock", or
"r038". For four token rows, a native variant name selects a renderer-qualified
option, for example {"mlp_down": "four_rows_native_v2"}. Unspecified projections
use the renderer's promoted configuration.
Stock multi-column callers use the renderer's column tile in their task
recipe. A one-column task recipe overlaunches masked CTAs by COLS times.
"""
from dataclasses import replace
import json
import os
from pathlib import Path

import agent_optimizations.iq4_streaming.graph as G
from flagmega.codegen.triton import iq4_q8_global_prefetch_renderer as global_prefetch
from flagmega.codegen.triton import iq4_q8_projection_consumer_renderer as projection
from flagmega.codegen.triton import iq4_q8_renderer as accepted
from flagmega.codegen.triton import iq4_q8_four_rows_renderer as four_rows
from flagmega.codegen.triton.candidates import TritonCandidateProposal, TritonCandidateProviderRegistry
from flagmega.codegen.triton.implementation import TritonImplementationModel
from flagmega.codegen.triton.selection import TritonTirSelectionPolicy
from flagmega.errors import CodegenError
from flagmega.ir.launch_recipe import TaskLaunchRecipe
from flagmega.rules.ntt.mtp4_gdn_cooperative import cooperative_node_options


def qualification(node):
    family = G.Q8_FAMILIES.get(node.op)
    if family not in ('iq4_q8_glu', 'iq4_q8_projection', 'iq4_q8_interleaved'):
        return None
    return global_prefetch.qualify(family, node.attrs['logical_n'], node.attrs['logical_k'])


class PersistentSelectionPolicy(TritonTirSelectionPolicy):
    def __init__(self, annotator, registry, schedules):
        super().__init__(annotator, registry)
        self.schedules = schedules

    def propose(self, module, target):
        selected = super().propose(module, target)
        nodes = []
        for node in selected.nodes:
            implementation = self.schedules.get(qualification(node))
            if implementation is not None and not cooperative_node_options(module, node):
                node = replace(node, metadata={**node.metadata,
                    'kernel_program_kind': implementation.parameters['program_kind'],
                    'kernel_num_warps': implementation.parameters['num_warps']})
            nodes.append(node)
        return replace(selected, nodes=tuple(nodes))


class PersistentProvider(G.Q8TIRProvider):
    def __init__(self, rows, schedules, stock_model):
        self.rows, self.schedules, self.stock_model = rows, schedules, stock_model

    def propose(self, node, context):
        expected = self.schedules.get(qualification(node))
        if expected is None:
            proposal = super().propose(node, replace(context, implementation_model=self.stock_model))
            if qualification(node) in set(projection.SHAPES) | {'logits', 'interleaved_q'}:
                family = G.Q8_FAMILIES[node.op]
                columns = accepted.multirow_column_tile(family, node.attrs['logical_k'], node.attrs['logical_n'])
                mapping = TaskLaunchRecipe(node.attrs['logical_n'], columns, 'ordinary').to_data()
                proposal = replace(proposal, candidates=tuple(replace(c,
                    parameters={**c.parameters, 'task_mapping': mapping}) for c in proposal.candidates))
            return proposal
        G.verify_q8_nodes(context.module)
        if context.module.metadata['tokens_per_call'] != self.rows:
            raise CodegenError('Multirow catalog does not match the token bucket.')
        installed = tuple(i for i in context.implementations(expected.family) if i.id == expected.id)
        if len(installed) != 1 or installed[0] != expected:
            raise CodegenError('Missing or stale multirow implementation: ' + expected.id)
        candidate = context.configure_implementation(installed[0],
            semantic_parameters={'task_mapping': expected.contract['row_epoch_recipe']},
            facts={'source_memory_scope': 'chip', 'result_memory_scope': 'chip',
                   'required_codegen_backend': 'triton',
                   'iq4_q8_plan_hash': G.Q8_PLAN, 'iq4_q8_numerical_hash': G.Q8_NUM})
        return TritonCandidateProposal((candidate,), candidate.id)


def configure(target, rows, staging_config=None):
    target = G.configure_q8_target(target)
    if rows == 1:
        return target
    if not 2 <= rows <= 5:
        raise CodegenError('Multirow schedules require 2..5 token rows.')
    config_path = os.environ.get('MTP_PROJECTION_CONFIG')
    explicit = json.loads(Path(config_path).read_text()) if config_path else {}
    overrides = {'mlp_down': 'stock', 'logits': 'stock', 'interleaved_q': 'stock', **explicit}
    allowed = set(projection.SHAPES) | {'logits', 'interleaved_q'}
    if set(overrides) - allowed:
        raise CodegenError('Unknown multirow sweep shape.')
    schedules = {'glu': global_prefetch.implementation(rows, 'glu')}
    for shape in sorted(allowed):
        if shape not in explicit and rows == 4 and shape in four_rows.SHAPES:
            # Decided by the native four-row default below, not by the sweep.
            continue
        choice = overrides.get(shape, None if shape in projection.SELECTED else 'r038')
        if choice == 'stock':
            continue
        if isinstance(choice, str) and choice in four_rows.QUALIFICATIONS:
            if rows != 4:
                raise CodegenError('Four-row native options require exactly four token rows.')
            schedules[shape] = four_rows.implementation(shape, variant=choice)
        elif choice == 'r038':
            schedules[shape] = global_prefetch.implementation(rows, shape)
        elif shape in projection.SHAPES:
            schedules[shape] = projection.implementation(rows, shape,
                None if choice is None else choice['config'],
                None if choice is None else choice.get('columns', 1))
        else:
            raise CodegenError('No R050 qualification for ' + shape)
    if rows == 4:
        # The native four-row renderer is the default for its five shapes, not
        # an override: an explicit ``MTP_PROJECTION_CONFIG`` choice wins, and
        # an explicit "stock" keeps the stock renderer.
        for shape in four_rows.SHAPES:
            if explicit.get(shape) == 'stock':
                continue
            schedules.setdefault(shape, four_rows.implementation(shape))
    schedules = {q: replace(i, parameters=G.canonical_data(i.parameters)) for q, i in schedules.items()}
    old = target.triton_implementation_model
    target.triton_implementation_model = TritonImplementationModel(
        (*old.implementations, *schedules.values()), old.preferences,
        name=old.name + '+multirow-%d' % rows)
    registry = TritonCandidateProviderRegistry()
    for provider in target.tir_selection_policy.registry.providers:
        registry.add(PersistentProvider(rows, schedules, old) if isinstance(provider, G.Q8TIRProvider) else provider)
    target.tir_selection_policy = PersistentSelectionPolicy(
        target.tir_selection_policy.workspace_annotator, registry, schedules)
    return target


def persistent_view(module):
    return module
