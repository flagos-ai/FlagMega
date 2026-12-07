# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.runtime.metax_prebound_launch import _BoundReplay, _check_engine
from flagmega.runtime.prepared import PreparedKernel
from flagmega.runtime.program_arguments import BoundProgram


class Chain:
    def __init__(self):
        self.calls = []


@pytest.fixture
def replay():
    class Tensor:
        shape = (4,)
        dtype = 'bf16'
        device = 'cuda:0'
        ptr = 16
        def data_ptr(self): return self.ptr
        def stride(self): return (1,)
        def storage_offset(self): return 0
        def untyped_storage(self): return NS(nbytes=lambda: 8)

    x = Tensor()
    log = []
    stream = NS(device='cuda:0', cuda_stream=17)
    cuda = NS(device=lambda dev: nullcontext(), is_current_stream_capturing=lambda: False,
              current_stream=lambda device: stream)
    tk = NS(cuda=cuda, Tensor=Tensor)
    module = NS(_device='cuda:0', _descriptor_specs=(), _dynamic_descriptor_indices=(),
                _program_dag=None, _metax_no_graph_regions={'launch_count': 2}, _pool_values={},
                _function_offset_values=(), _require_prepared=lambda: None, _validate_external_arguments=lambda x: None)
    bindings = [{'kind': 'argument', 'source': 0}]
    kernels = []
    for idx in (1, 2):
        kernel = object.__new__(PreparedKernel)
        kernel.compiled_kernel = NS(metadata=NS(target=NS(backend='maca', warp_size=64)), packed_metadata=(4,),
                                    function=idx, run=lambda *args: log.append(args))
        kernel._global_scratch = None
        kernel.grid = (32, 1, 1)
        kernel.contract = NS(requires_grid_wide_sync=False, diagnostic_resources=None)
        kernel._arguments = (x,)
        kernel._dynamic_indices = (0,)
        kernel._pointer_alignments = {0: 16}
        kernels.append(BoundProgram(kernel, bindings, [0], [0]))
    module._prepared = tuple(kernels)
    result = object.__new__(_BoundReplay)
    result._initialize(module, tk, (x,), stream)
    result._knobs = NS(HookChain=Chain, runtime=NS(launch_enter_hook=Chain(), launch_exit_hook=None))
    result._distributed = lambda: NS(is_lite_mode=False)
    return result, log, x, cuda, module


def test_prebound_order_and_exact_launch_arguments(replay):
    launch, log, x, _, _ = replay
    launch(); launch()
    assert log == [(32, 1, 1, 17, fn, (4,), None, None, None, x) for fn in (1, 2, 1, 2)]


@pytest.mark.parametrize('case', ['storage', 'stream', 'capture', 'reprepare', 'hooks', 'reentry', 'distributed'])
def test_prebound_rejects_stale_or_unsafe_environment_before_issue(replay, case):
    launch, log, x, cuda, module = replay
    if case == 'storage': x.ptr = 32
    if case == 'stream': cuda.current_stream = lambda device: NS(device=device, cuda_stream=42)
    if case == 'capture': cuda.is_current_stream_capturing = lambda: True
    if case == 'reprepare': module._prepared = tuple(list(module._prepared))
    if case == 'hooks': launch._knobs.runtime.launch_enter_hook.calls.append(lambda: None)
    if case == 'reentry': launch._busy = True
    if case == 'distributed': launch._distributed = lambda: NS(is_lite_mode=True)
    with pytest.raises(RuntimeContractError, match='C550 prebound replay'):
        launch()
    assert log == []


def test_poisons_after_first_launcher_fault(replay):
    launch, log, *_ = replay
    def fault(*args): raise ValueError('first failure')
    launch._runs = ((fault, ()), launch._runs[1])
    with pytest.raises(ValueError, match='first failure'): launch()
    with pytest.raises(RuntimeContractError, match='retired'): launch()
    assert log == []


def test_partial_issue_retires_binding_without_replaying_any_row(replay):
    launch, log, *_ = replay
    first, second = launch._runs

    def fault(*args):
        log.append(('fault', args[4]))
        raise ValueError('second launcher fault')

    launch._runs = (first, (fault, second[1]), second)
    with pytest.raises(ValueError, match='second launcher fault'):
        launch()
    with pytest.raises(RuntimeContractError, match='retired'):
        launch()
    assert len(log) == 2 and log[0][4] == 1 and log[1] == ('fault', 2)


def test_unknown_falseish_hook_is_not_treated_as_an_empty_chain():
    knobs = NS(HookChain=Chain, runtime=NS(launch_enter_hook=[], launch_exit_hook=None))
    with pytest.raises(RuntimeContractError, match='hooks'):
        _check_engine(knobs, lambda: NS(is_lite_mode=False))
