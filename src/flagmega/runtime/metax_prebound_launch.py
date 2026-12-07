# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fixed-root ordinary replay using the same prepared Triton launchers."""
from threading import get_ident

from flagmega.errors import RuntimeContractError
from .prepared import PreparedKernel
from .program_arguments import BoundProgram, project_arguments


def _error(reason):
    raise RuntimeContractError(f'C550 prebound replay: {reason}.')


def _stream(torch, device):
    cuda = torch.cuda
    stream = cuda.current_stream(device)
    if str(stream.device) != str(device):
        _error('current stream device changed')
    if cuda.is_current_stream_capturing() is not False:
        _error('requires the current noncapturing stream')
    if type(stream.cuda_stream) is not int or stream.cuda_stream <= 0:
        _error('requires an explicit non-default current stream')
    return stream


def _tensor_key(value):
    return (value.data_ptr(), tuple(value.shape), tuple(value.stride()), value.dtype, value.device,
            value.storage_offset(), value.untyped_storage().nbytes())


def _check_engine(knobs, distributed):
    for hook in (knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook):
        if hook is not None and not (
                type(hook) is getattr(knobs, 'HookChain', None) and hook.calls == []):
            _error('cannot bypass Triton launch hooks')
    if distributed().is_lite_mode:
        _error('distributed launcher ABI is unsupported')


class _BoundReplay:
    """Single-thread/current-stream callable retaining all projection views."""

    def __init__(self, module, torch, external):
        from triton import knobs
        from triton.runtime._distributed import DistributedRtContext
        from triton.runtime.driver import driver

        with torch.cuda.device(module._device):
            stream = _stream(torch, module._device)
            _check_engine(knobs, DistributedRtContext)
            target = driver.active.get_current_target()
            if target.backend != 'maca' or target.warp_size != 64:
                _error('requires the MACA 64-lane launcher ABI')
            self._initialize(module, torch, external, stream)
        self._knobs, self._distributed = knobs, DistributedRtContext

    def _initialize(self, module, torch, external, stream):
        if (module._metax_no_graph_regions is None or module._program_dag is not None
                or module._descriptor_specs or module._dynamic_descriptor_indices):
            _error('requires verified ordinary regions without descriptors or DAG')
        module._require_prepared()
        module._validate_external_arguments(external)
        self._module, self._torch, self._stream = module, torch, stream
        self._prepared, self._thread = module._prepared, get_ident()
        self._busy = self._failed = False
        runs, mutable = [], {}
        for value in (*external, *module._pool_values.values(), *module._function_offset_values):
            if isinstance(value, torch.Tensor):
                mutable[id(value)] = value
        if len(self._prepared) != module._metax_no_graph_regions['launch_count']:
            _error('prepared schedule changed')
        for bound in self._prepared:
            if type(bound) is not BoundProgram or type(bound.prepared) is not PreparedKernel:
                _error('unrecognized prepared launcher')
            kernel = bound.prepared
            ck, md = kernel.compiled_kernel, kernel.compiled_kernel.metadata
            if (kernel._global_scratch is not None or getattr(md, 'global_scratch_size', 0)
                    or getattr(md, 'profile_scratch_size', 0)
                    or getattr(md, 'launch_cooperative_grid', False)
                    or kernel.contract.requires_grid_wide_sync or kernel.contract.diagnostic_resources is not None
                    or md.target.backend != 'maca' or md.target.warp_size != 64):
                _error('scratch, cooperative, diagnostic or foreign ABI is unsupported')
            if len(bound._root_dynamic) != len(external):
                _error('dynamic roots do not match the verified signature')
            args = list(kernel._arguments)
            for i, value in zip(kernel._dynamic_indices, project_arguments(
                    bound._bindings, dict(zip(bound._root_dynamic, external, strict=True))), strict=True):
                if kernel._pointer_alignments.get(i, 1) > 1 and (
                        not isinstance(value, torch.Tensor) or value.data_ptr() % kernel._pointer_alignments[i]):
                    _error('compiled pointer alignment mismatch')
                args[i] = value
            for value in args:
                if not isinstance(value, (torch.Tensor, bool, int, float)):
                    _error('unknown argument type')
            # This is exactly PreparedKernel's ordinary launcher invocation:
            # no custom argument packing or driver ABI reinterpretation.
            runs.append((ck.run, (*kernel.grid, stream.cuda_stream, ck.function,
                                 ck.packed_metadata, None, None, None, *args)))
        self._runs = tuple(runs)
        self._pool_ids = tuple((key, id(value)) for key, value in module._pool_values.items())
        self._offset_ids = tuple(map(id, module._function_offset_values))
        self._roots = tuple((value, _tensor_key(value)) for value in mutable.values())

    def __call__(self):
        if self._failed or self._busy or get_ident() != self._thread:
            _error('retired, concurrent or foreign-thread binding')
        if (self._module._prepared is not self._prepared
                or tuple((k, id(v)) for k, v in self._module._pool_values.items()) != self._pool_ids
                or tuple(map(id, self._module._function_offset_values)) != self._offset_ids):
            _error('runtime has been closed or re-prepared')
        with self._torch.cuda.device(self._module._device):
            if _stream(self._torch, self._module._device) != self._stream:
                _error('binding belongs to a different stream')
            _check_engine(self._knobs, self._distributed)
            if any(_tensor_key(value) != key for value, key in self._roots):
                _error('a bound tensor changed data pointer or storage contract')
            self._busy = True
            try:
                for launch, args in self._runs:
                    launch(*args)
            except BaseException:
                self._failed = True
                raise
            finally:
                self._busy = False
