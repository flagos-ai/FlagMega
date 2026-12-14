# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in single-card C550 integration; no timing or production defaults."""
from pathlib import Path
import json
import os
import sys

import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(os.environ.get('FLAGMEGA_TEST_C550') != '1',
                                                reason='requires an explicitly reserved C550')]


def _device():
    import flagmega
    import torch
    import triton
    from triton.runtime.driver import driver

    root = Path(__file__).resolve().parents[3]
    assert Path(flagmega.__file__).resolve().is_relative_to(root / 'src')
    assert 'triton.flagmega' not in sys.modules
    mask = os.environ.get('MACA_VISIBLE_DEVICES')
    assert mask in {'0', '1', '2', '3', '4', '5', '7'} and os.environ.get('CUDA_VISIBLE_DEVICES') == mask
    assert torch.version.maca is not None and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert props.name == 'MetaX C550' and driver.active.get_current_target().backend == 'maca'
    expected = os.environ['FLAGMEGA_TEST_C550_UUID']
    assert str(props.uuid) == expected
    print('standalone:', flagmega.__file__, 'engine:', triton.__file__, 'MACA:', torch.version.maca, 'GPU:', mask, expected)
    return torch


def _artifact(tmp_path, imported, checkpoint=None):
    from flagmega.artifacts import write_artifact
    from flagmega.compiler import Compiler
    from flagmega.options import CompileOptions
    from flagmega.runtime import load

    model = Compiler(CompileOptions(target='metax-c550', codegen_backend='triton')).compile(imported).module
    package = write_artifact(model, tmp_path / 'ordinary', target='metax-c550',
                             emit_executable=True, checkpoint=checkpoint)
    d = json.loads((package / 'artifact.json').read_bytes())['codegen']
    assert d['platform'] == 'metax' and d['target_architecture'] == 'c550'
    assert d['kernels'] and all(not k['requires_grid_wide_sync'] for k in d['kernels'])
    print('ordered ordinary launches:', len(d['kernels']))
    obj = load(package, device='cuda:0')
    assert type(obj).__module__.startswith('flagmega.') and 'triton.flagmega' not in sys.modules
    return obj


def _bytes(t):
    import torch

    return t.detach().cpu().contiguous().view(torch.uint8).reshape(-1)


def test_bf16_ordinary_eager_and_graph(tmp_path):
    torch = _device()
    from flagmega import ir

    b = ir.IRBuilder(dialect='high_level', stage='imported')
    ty = ir.tensor_type('bfloat16', [1024])
    x, y = b.var('x', ty, id='x'), b.var('y', ty, id='y')
    z = b.call('math.add', [x, y], ty, id='z')
    b.function('main', [x, y], [z])
    rt = _artifact(tmp_path, b.build(entry='main'))
    x, y, z = (torch.empty(1024, dtype=torch.bfloat16, device='cuda:0') for _ in range(3))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        rt.prepare(x, y, output=z)
        x.zero_(); y.zero_(); rt.run_into(z, x, y, stream=stream.cuda_stream)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        rt.run_into(z, x, y, stream=stream.cuda_stream)
    for i in range(3):
        a = ((torch.arange(1024, dtype=torch.float32) % 31) - 15) * (i + 1) / 16
        v = ((torch.arange(1024, dtype=torch.float32) % 13) - 6) / 32
        expect = (a + v).to(torch.bfloat16)
        with torch.cuda.stream(stream):
            x.copy_(a); y.copy_(v); rt.run_into(z, x, y, stream=stream.cuda_stream)
        stream.synchronize()
        assert torch.equal(_bytes(z), _bytes(expect))
        with torch.cuda.stream(stream):
            z.fill_(float('nan')); graph.replay()
        stream.synchronize()
        assert torch.equal(_bytes(z), _bytes(expect))
    graph.reset()
    rt.close()


def test_tiny_qwen_decode_eager_graph_and_torch_reference(tmp_path):
    torch = _device()
    from flagmega.evaluator import CheckpointWeightResolver, TorchEvaluator, create_paged_attention_state
    from flagmega.importer import import_qwen3_model
    from tests.qwen3.helpers import full_checkpoint

    ck = full_checkpoint(num_hidden_layers=2)
    imported = import_qwen3_model(ck)
    rt = _artifact(tmp_path, imported, ck)
    stream = torch.cuda.Stream()
    state_e, state_g = rt.create_state(), rt.create_state()
    state_ref = create_paged_attention_state(rt.state_config, device='cpu')
    evaluator = TorchEvaluator(CheckpointWeightResolver(ck, device='cpu'))
    ie = torch.tensor([3], dtype=torch.int32, device='cuda:0')
    ig = ie.clone()
    le, ne = rt.create_outputs()
    lg, ng = rt.create_outputs()
    torch.cuda.synchronize()
    # Warm the exact capture bindings, then restore every public state tensor.
    fields = ('kv_caches', 'query_start_loc', 'seq_lens', 'slot_mapping', 'block_table')
    snapshots = {k: getattr(state_g, k).clone() for k in fields}
    with torch.cuda.stream(stream):
        rt.prepare(ig, state_g, logits=lg, next_token=ng)
        rt.run_into(lg, ng, ig, state_g, stream=stream.cuda_stream)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        rt.run_into(lg, ng, ig, state_g, stream=stream.cuda_stream)
    with torch.cuda.stream(stream):
        for k, t in snapshots.items():
            getattr(state_g, k).copy_(t)
    stream.synchronize()
    token = 3
    for step in range(3):
        prior = state_e.kv_caches.cpu().clone()
        ref_logits, ref_token, _ = evaluator.run(imported, {
            'input_ids': torch.tensor([token], dtype=torch.int32), 'paged_attention_kv_cache': state_ref})
        assert int(ie.item()) == int(ig.item()) == token
        with torch.cuda.stream(stream):
            rt.run_into(le, ne, ie, state_e, stream=stream.cuda_stream)
            graph.replay()
        stream.synchronize()
        for a, b in ((le, lg), (ne, ng), *((getattr(state_e,k), getattr(state_g,k)) for k in fields)):
            assert torch.equal(_bytes(a), _bytes(b))
        assert all(state_e.seq_lens.cpu().flatten() == step + 1)
        slot = int(state_e.slot_mapping.item())
        assert slot == int(state_ref.slot_mapping.item())
        page, pos = divmod(slot, state_e.kv_caches.shape[3])
        changed = state_e.kv_caches.cpu().clone()
        assert not torch.equal(changed[page, :, :, pos], prior[page, :, :, pos])
        changed[page, :, :, pos].copy_(prior[page, :, :, pos])
        assert torch.equal(_bytes(changed), _bytes(prior))
        # Independent CPU evaluator uses a different BF16 reduction order.
        torch.testing.assert_close(le.cpu(), ref_logits, atol=0.15, rtol=0.04)
        torch.testing.assert_close(state_e.kv_caches.cpu(), state_ref.kv_caches, atol=1/128, rtol=0.04)
        token = int(ne.item())
        assert token == int(le.argmax().item()) == int(ref_token.item())
        with torch.cuda.stream(stream):
            ie.copy_(ne); ig.copy_(ng)
        stream.synchronize()
    graph.reset()
    rt.close()
    assert 'triton.flagmega' not in sys.modules
