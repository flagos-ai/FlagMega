# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Non-pointwise owners preserve numeric conversion boundaries in registers."""
from tests.compiler_host import compiler_for_target

from dataclasses import replace
import pytest
from flagmega import ir as fm
from flagmega.compiler.core.codegen.triton.layout.fusion import fusion_rules
from flagmega.compiler.core.passes.core.rewriter import DataflowPass
from flagmega.compiler.core.rewrite.engine.utility import make_node
from tests.devices import is_nvidia_sm90


def graph(mode, *, shared=False):
    mesh = fm.Placement((2, 2), 'yx', 'bb')
    lanes = (8, ) if mode == 'broadcast_vector' else ()
    tensor = fm.tensor_type(fm.vector_type('bfloat16', lanes) if lanes else 'bfloat16', (1, 1, 8 if lanes else 64))
    if mode.startswith('reduce'):
        tensor = fm.tensor_type('float32', (1, 4, 64))
    source = fm.Node('x', 'builtin.var', (), fm.DistributedType(tensor, (fm.SBP.broadcast(), ) * 3, mesh),
                     attrs={'name': 'x'})
    if mode.startswith('broadcast'):
        base = make_node('tensors.broadcast_to', 'broadcast', (source, ), {'shape': (1, 4, 8 if lanes else 64)}, {})
        root = make_node('tensors.cast', 'wide', (base, ),
                         {'dtype': fm.vector_type('float32', lanes) if lanes else 'float32'}, {})
        nodes = [source, base, root]
    else:
        narrow = make_node('tensors.cast', 'narrow', (source, ), {'dtype': 'bfloat16'}, {})
        base = make_node('math.reduce_sum', 'sum', (narrow, ),
                         {'axes': () if 'identity' in mode else (1, ), 'keep_dims': False, 'output_lanes': (8, )}, {})
        root = base
        nodes = [source, narrow, base]
        if mode.endswith('_post'):
            root = make_node('tensors.cast', 'wide', (base, ), {'dtype': fm.vector_type('float32', (8, ))}, {})
            nodes.append(root)
    outputs = [root.id]
    if shared:
        outputs.append(base.id if mode.startswith('broadcast') else 'narrow')
    return fm.verify_module(
        fm.IRModule('distributed', 'distribute', tuple(nodes), (fm.Function('main', ('x', ), tuple(outputs)), ),
                    'main', metadata={'auto_distribution': {'placement': mesh.to_data()}}))


@pytest.mark.parametrize('mode', ['broadcast', 'reduce'])
def test_shared_observable_conversion_is_not_erased(mode):
    source = graph(mode, shared=True)
    result = fm.verify_module(DataflowPass('Fuse', fusion_rules()).run(source))
    assert any(n.op == 'tensors.cast' for n in result.nodes)


def test_partial_reduction_does_not_absorb_numeric_boundaries():
    source = graph('reduce_post')
    x = replace(
        source.node_map['x'],
        type=replace(source.node_map['x'].type, axis_policies=(fm.SBP.broadcast(), fm.SBP.split_contiguous(
            (0, ), 2), fm.SBP.broadcast())))
    narrow = make_node('tensors.cast', 'narrow', (x, ), {'dtype': 'bfloat16'}, {})
    sum_ = make_node('math.reduce_sum', 'sum', (narrow, ), {'axes': (1, ), 'keep_dims': False, 'output_lanes': (8, )},
                     {})
    wide = make_node('tensors.cast', 'wide', (sum_, ), {'dtype': fm.vector_type('float32', (8, ))}, {})
    source = fm.verify_module(replace(source, nodes=(x, narrow, sum_, wide)))
    assert sum_.type.partial is not None
    result = fm.verify_module(DataflowPass('Fuse', fusion_rules()).run(source))
    assert result.node_map['narrow'].op == result.node_map['wide'].op == 'tensors.cast'


def compile_numeric_boundary(mode, tiled, fused):
    from flagmega.compiler.core.options import CompileOptions
    from flagmega.compiler.targets import NvidiaSm90Target

    source = graph(mode)
    mesh = source.node_map['x'].type.placement
    catalog = NvidiaSm90Target().triton_implementation_model
    if tiled:
        base = catalog.implementation('tir.reduce_sum.portable')
        impl = replace(base, id='tir.reduce_sum.tiled_rows', variant='tiled_rows',
                       parameters={**base.parameters, 'row_tile': 16}, priority=200)
        catalog = replace(catalog, implementations=(*catalog.implementations, impl))

    class Target(NvidiaSm90Target):

        def pre_post_ops_rules(self):
            return fusion_rules() if fused else ()

    target = Target(triton_implementation_model=catalog).with_placement(mesh)
    compiler = compiler_for_target(target, CompileOptions(placement=mesh))
    return compiler.compile(source).module


@pytest.mark.parametrize('fused', [False, True])
def test_register_tiled_reduction_can_run_in_one_program(tmp_path, fused):
    from flagmega.artifacts import load_artifact, write_artifact

    compiled = compile_numeric_boundary('reduce', tiled=True, fused=fused)
    reductions = [k.dispatch.microkernel for k in compiled.kernel_definitions
                  if k.dispatch.semantic_op == 'math.reduce_sum']
    assert len(reductions) == 1 and reductions[0].variant == 'tiled_rows'
    artifact = write_artifact(compiled, tmp_path / 'artifact', target='nvidia-sm90', emit_executable=True)
    manifest, _ = load_artifact(artifact)
    assert not manifest['codegen'].get('kernels')


@pytest.mark.parametrize('mode,tiled', [('broadcast', False), ('broadcast_vector', False), ('reduce', False),
                                        ('reduce_post', False), ('reduce', True), ('reduce_post', True),
                                        ('reduce_identity', False), ('reduce_identity_post', True)])
@pytest.mark.gpu
def test_device_numeric_boundaries_preserve_all_output_bits(mode, tiled, tmp_path):
    import torch
    from math import prod
    from flagmega.artifacts import write_artifact
    from flagmega.runtime import load
    from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime as Run

    if not is_nvidia_sm90():
        pytest.skip('SM90 required')
    runtimes = []
    outputs = []
    arguments = []
    guards = []
    shared = {}

    def allocate(kind):
        kind = fm.logical_type(kind)
        shape = tuple(d.fixed_value for d in kind.shape) + tuple(getattr(kind.dtype, 'lanes', ()))
        dtype = getattr(torch, getattr(kind.dtype, 'elem_type', kind.dtype).value)
        raw = torch.full((prod(shape) + 32, ), 123, dtype=dtype, device='cuda')
        guards.append(raw)
        return raw[16:-16].reshape(shape)

    try:
        for fused in (False, True):
            compiled = compile_numeric_boundary(mode, tiled, fused)
            assert (not any(k.dispatch.semantic_op == 'tensors.cast' for k in compiled.kernel_definitions)) == fused
            runtime = load(write_artifact(compiled, tmp_path / str(fused), target='nvidia-sm90', emit_executable=True),
                           device='cuda:0')
            runtimes.append(runtime)
            binding = runtime.buffer_plan.function_map[compiled.entry]
            values = {}
            for value, names in binding.parameters:
                if value not in shared:
                    shared[value] = allocate(compiled.node_map[value].type)
                values[names[0]] = shared[value]
            value, names = binding.outputs[0]
            result = allocate(compiled.node_map[value].type)
            values[names[0]] = result
            outputs.append(result)
            args = tuple(values[spec['buffer']] for spec in runtime.external_arguments)
            arguments.append(args)
            Run.prepare(runtime, *args)
            assert runtime.resource_report['spill_bytes'] == 0
        generator = torch.Generator().manual_seed(4218)
        for mutation in range(6):
            x = torch.randn(shared['x'].shape, generator=generator) * 2
            if mutation == 1:
                x = torch.ldexp(x, (torch.arange(x.numel()).reshape(x.shape) % 31 - 15).int())
            if mode.startswith('broadcast'):
                x = x.bfloat16()
            shared['x'].copy_(x)
            for runtime, args, output in zip(runtimes, arguments, outputs, strict=True):
                output.fill_(-17)
                Run.run_into(runtime, *args)
            torch.cuda.synchronize()
            assert torch.equal(outputs[0].view(torch.uint8).flatten(), outputs[1].view(torch.uint8).flatten())
            expected = (x.expand(1, 4, *x.shape[2:]).float() if mode.startswith('broadcast') else x.bfloat16().reshape(
                1, 4, 8, 8) if 'identity' in mode else x.bfloat16().float().sum(1).bfloat16().reshape(1, 8, 8))
            if mode.endswith('_post'):
                expected = expected.float()
            torch.testing.assert_close(outputs[1].cpu(), expected, rtol=0, atol=0)
            for raw in guards:
                assert bool((raw[:16] == 123).all()) and bool((raw[-16:] == 123).all())
    finally:
        for runtime in runtimes:
            runtime.close()
