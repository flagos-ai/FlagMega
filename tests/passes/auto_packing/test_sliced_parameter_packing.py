# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static slices of one weight can supply several packed callee arguments."""

import torch
from flagmega import ir as fm
from tests.compiler_host import packing_candidates
from flagmega.compiler import Compiler
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator, materialize_constant_assets
from flagmega.compiler.core.passes.core.constants import freeze_constant_islands
from flagmega.compiler.core.passes.functions import function_nodes


class PartitionedProjection(fm.Module):

    def forward(self):
        activation = fm.tensor_type('bfloat16', (1, 64))
        weight = fm.tensor_type('bfloat16', (128, 64))
        x = self.input('worker_x', activation, id='worker_x', metadata={'function_parameter': 'worker'})
        w = self.input('worker_w', weight, id='worker_w', metadata={'function_parameter': 'worker'})
        outputs = []
        for p in range(2):
            a = fm.F.tensors.slice(x, starts=(32 * p, ), ends=(32 * (p + 1), ), axes=(1, ))
            b = fm.F.tensors.slice(w, starts=(32 * p, ), ends=(32 * (p + 1), ), axes=(1, ))
            outputs.append(fm.F.math.matmul(a, b, transpose_b=True, name=f'dot_{p}'))
        self.function('worker', (x, w), outputs, attrs={'reusable': True, 'calling_convention': 'device'})
        value = self.input('value', activation, id='value')
        actual_w = self.weight('weight', weight, source='memory', key='weight', id='weight')
        call = fm.F.builtin.call(value, actual_w, callee='worker',
                                 result_type=fm.TupleType(tuple(n.type for n in outputs)))
        self.function('main', (value, ), fm.F.tensors.get_items(call, 0, 1))


def test_slice_of_runtime_tensor_does_not_acquire_offline_weight_provenance():

    class RuntimeProjection(fm.Module):

        def forward(self):
            value = self.input('value', fm.tensor_type('bfloat16', (1, 32)))
            weight = self.input('weight', fm.tensor_type('bfloat16', (128, 64)))
            sliced = fm.F.tensors.slice(weight, starts=(0, ), ends=(32, ), axes=(1, ))
            output = fm.F.math.matmul(value, sliced, transpose_b=True, name='projection')
            self.function('main', (value, weight), (output, ))

    source = RuntimeProjection(dialect='high_level', stage='imported', entry='main').build()
    proposed = packing_candidates(Compiler(), source)
    assert not any(p.id == 'packing.projection' for p in proposed.selection_points)
