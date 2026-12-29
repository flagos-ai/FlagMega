# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structured invocations over shared, function-scoped program definitions.

This contract describes control order. Physical call frames and loop transfers
remain owned by FunctionBufferPlan and executable TIR, rather than being
invented by an invocation list or a runtime pointer-expression parser.
"""
from collections.abc import Mapping
from dataclasses import dataclass

from flagmega.errors import IRSchemaError, IRVerificationError

PROGRAM_EXECUTION_SCHEMA = 'flagmega.structured-program-execution/v1'
_VALID_QUEUE_KINDS = frozenset({'compute', 'copy', 'collective'})
_VALID_TRANSFER_KINDS = frozenset({'copy', 'gather', 'scatter', 'bank_stage'})
_VALID_COPY_KINDS = frozenset({'h2d', 'd2h', 'd2d', 'h2h'})
_VALID_ACTION_KINDS = frozenset({'resolve_indirect_transfer', 'update_graph_memcpy', 'host_callback'})


def _name(value, label: str = 'name'):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise IRSchemaError(f'Structured execution requires nonempty, unpadded string for {label}.')
    return value


def _optional_name(value, label: str) -> str | None:
    return None if value is None else _name(value, label)


def _str_tuple(values, label: str, *, unique: bool = False) -> tuple[str, ...]:
    if not isinstance(values, (tuple, list)):
        raise IRSchemaError(f'{label} must be a sequence of strings.')
    items = tuple(_name(item, label) for item in values)
    if unique and len(set(items)) != len(items):
        raise IRSchemaError(f'{label} entries must be unique non-empty strings.')
    return items


@dataclass(frozen=True)
class ProgramInvocation:
    symbol: str
    device_domain: str | None = None
    queue_kind: str | None = None
    stream_index: int | None = None
    depends_on: tuple[str, ...] = ()

    def __post_init__(self):
        _name(self.symbol, 'ProgramInvocation.symbol')
        _optional_name(self.device_domain, 'ProgramInvocation.device_domain')
        if self.queue_kind is not None and self.queue_kind not in _VALID_QUEUE_KINDS:
            raise IRSchemaError(f'Unknown ProgramInvocation queue_kind {self.queue_kind!r}.')
        if self.stream_index is not None and (type(self.stream_index) is not int or self.stream_index < 0):
            raise IRSchemaError('ProgramInvocation stream_index must be a non-negative int.')
        object.__setattr__(self, 'depends_on', _str_tuple(self.depends_on, 'ProgramInvocation.depends_on', unique=True))

    def to_data(self):
        data = {'kind': 'program', 'symbol': self.symbol}
        if self.device_domain is not None:
            data['device_domain'] = self.device_domain
        if self.queue_kind is not None:
            data['queue_kind'] = self.queue_kind
        if self.stream_index is not None:
            data['stream_index'] = self.stream_index
        if self.depends_on:
            data['depends_on'] = list(self.depends_on)
        return data


@dataclass(frozen=True)
class TransferInvocation:
    """Static or indirect asynchronous cross-domain memory transfer step."""

    name: str
    src_device_domain: str
    dst_device_domain: str
    src_buffer: str
    dst_buffer: str
    nbytes: int | None = None
    indirect_indices_buffer: str | None = None
    axis: int = 0
    prefetch_depth: int = 1
    stream_index: int = 0
    depends_on: tuple[str, ...] = ()
    transfer_kind: str = 'copy'
    copy_kind: str | None = None
    extra_inputs: tuple[str, ...] = ()

    def __post_init__(self):
        _name(self.name, 'TransferInvocation.name')
        _name(self.src_device_domain, 'TransferInvocation.src_device_domain')
        _name(self.dst_device_domain, 'TransferInvocation.dst_device_domain')
        _name(self.src_buffer, 'TransferInvocation.src_buffer')
        _name(self.dst_buffer, 'TransferInvocation.dst_buffer')
        _optional_name(self.indirect_indices_buffer, 'TransferInvocation.indirect_indices_buffer')
        if self.transfer_kind not in _VALID_TRANSFER_KINDS:
            raise IRSchemaError(f'Unknown TransferInvocation transfer_kind {self.transfer_kind!r}.')
        if self.copy_kind is not None and self.copy_kind not in _VALID_COPY_KINDS:
            raise IRSchemaError(f'Unknown TransferInvocation copy_kind {self.copy_kind!r}.')
        if self.nbytes is not None and (type(self.nbytes) is not int or self.nbytes < 0):
            raise IRSchemaError('TransferInvocation nbytes must be a non-negative int or None.')
        if type(self.axis) is not int or self.axis < 0:
            raise IRSchemaError('TransferInvocation axis must be a non-negative int.')
        if type(self.prefetch_depth) is not int or self.prefetch_depth < 1:
            raise IRSchemaError('TransferInvocation prefetch_depth must be a positive int.')
        if type(self.stream_index) is not int or self.stream_index < 0:
            raise IRSchemaError('TransferInvocation stream_index must be a non-negative int.')
        deps = _str_tuple(self.depends_on, 'TransferInvocation.depends_on', unique=True)
        object.__setattr__(self, 'depends_on', deps)
        object.__setattr__(self, 'extra_inputs', _str_tuple(self.extra_inputs, 'TransferInvocation.extra_inputs'))

    @property
    def is_indirect(self) -> bool:
        return self.indirect_indices_buffer is not None

    def to_data(self):
        data = {
            'kind': 'transfer',
            'name': self.name,
            'src_device_domain': self.src_device_domain,
            'dst_device_domain': self.dst_device_domain,
            'src_buffer': self.src_buffer,
            'dst_buffer': self.dst_buffer,
            'axis': self.axis,
            'prefetch_depth': self.prefetch_depth,
            'stream_index': self.stream_index,
            'transfer_kind': self.transfer_kind,
        }
        if self.copy_kind is not None:
            data['copy_kind'] = self.copy_kind
        if self.nbytes is not None:
            data['nbytes'] = self.nbytes
        if self.indirect_indices_buffer is not None:
            data['indirect_indices_buffer'] = self.indirect_indices_buffer
        if self.extra_inputs:
            data['extra_inputs'] = list(self.extra_inputs)
        if self.depends_on:
            data['depends_on'] = list(self.depends_on)
        return data


@dataclass(frozen=True)
class HostActionInvocation:
    """Explicit host-side synchronization or dynamic transfer-resolution step."""

    name: str
    action_kind: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()

    def __post_init__(self):
        _name(self.name, 'HostActionInvocation.name')
        if self.action_kind not in _VALID_ACTION_KINDS:
            raise IRSchemaError(f'Unknown HostActionInvocation action_kind {self.action_kind!r}.')
        object.__setattr__(self, 'inputs', _str_tuple(self.inputs, 'HostActionInvocation.inputs'))
        object.__setattr__(self, 'outputs', _str_tuple(self.outputs, 'HostActionInvocation.outputs'))
        object.__setattr__(
            self, 'depends_on', _str_tuple(self.depends_on, 'HostActionInvocation.depends_on', unique=True),
        )

    def to_data(self):
        data = {
            'kind': 'host_action',
            'name': self.name,
            'action_kind': self.action_kind,
            'inputs': list(self.inputs),
            'outputs': list(self.outputs),
        }
        if self.depends_on:
            data['depends_on'] = list(self.depends_on)
        return data


@dataclass(frozen=True)
class GraphCaptureRegion:
    """Explicit device-graph boundary covering kernel, transfer, and host nodes."""

    name: str
    device_domain: str
    steps: tuple[ProgramInvocation | TransferInvocation | HostActionInvocation, ...]
    capture_mode: str = 'explicit_graph'

    def __post_init__(self):
        _name(self.name, 'GraphCaptureRegion.name')
        _name(self.device_domain, 'GraphCaptureRegion.device_domain')
        if self.capture_mode not in {'explicit_graph', 'stream_capture'}:
            raise IRSchemaError(f'Unknown GraphCaptureRegion capture_mode {self.capture_mode!r}.')
        steps = tuple(self.steps)
        if not steps or any(
            not isinstance(item, (ProgramInvocation, TransferInvocation, HostActionInvocation))
            for item in steps
        ):
            raise IRSchemaError('GraphCaptureRegion requires non-empty Program/Transfer/HostAction steps.')
        object.__setattr__(self, 'steps', steps)

    def to_data(self):
        return {
            'kind': 'graph_region',
            'name': self.name,
            'device_domain': self.device_domain,
            'capture_mode': self.capture_mode,
            'steps': [step.to_data() for step in self.steps],
        }


@dataclass(frozen=True)
class CallInvocation:
    call: str
    callee: str

    def __post_init__(self):
        _name(self.call, 'CallInvocation.call')
        _name(self.callee, 'CallInvocation.callee')

    def to_data(self):
        return {'kind': 'call', 'call': self.call, 'callee': self.callee}


@dataclass(frozen=True)
class LoopInvocation:
    call: str
    callee: str
    start: int
    stop: int
    step: int

    def __post_init__(self):
        _name(self.call, 'LoopInvocation.call')
        _name(self.callee, 'LoopInvocation.callee')
        if any(type(v) is not int for v in (self.start, self.stop, self.step)) or self.step == 0:
            raise IRSchemaError('Structured loop bounds must be integers with a nonzero step.')

    def to_data(self):
        return {'kind': 'loop', 'call': self.call, 'callee': self.callee,
                'start': self.start, 'stop': self.stop, 'step': self.step}


ExecutionStep = (
    ProgramInvocation | CallInvocation | LoopInvocation
    | TransferInvocation | HostActionInvocation | GraphCaptureRegion
)


def invocation_from_data(data):
    if not isinstance(data, Mapping):
        raise IRSchemaError('Structured invocation must be a mapping.')
    kind = data.get('kind')
    if not isinstance(kind, str):
        raise IRSchemaError('Structured invocation kind must be named.')
    if kind == 'graph_region':
        allowed = {'kind', 'name', 'device_domain', 'steps', 'capture_mode'}
        if not {'name', 'device_domain', 'steps'}.issubset(data) or not set(data).issubset(allowed):
            raise IRSchemaError('GraphCaptureRegion has unknown or missing fields.')
        raw_steps = data['steps']
        if not isinstance(raw_steps, (tuple, list)):
            raise IRSchemaError('GraphCaptureRegion steps must be a sequence.')
        return GraphCaptureRegion(
            name=_name(data['name'], 'GraphCaptureRegion.name'),
            device_domain=_name(data['device_domain'], 'GraphCaptureRegion.device_domain'),
            steps=tuple(invocation_from_data(step) for step in raw_steps),
            capture_mode=_name(data.get('capture_mode', 'explicit_graph'), 'GraphCaptureRegion.capture_mode'),
        )
    cls_map = {
        'program': ProgramInvocation,
        'call': CallInvocation,
        'loop': LoopInvocation,
        'transfer': TransferInvocation,
        'host_action': HostActionInvocation,
    }
    cls = cls_map.get(kind)
    if cls is None:
        raise IRSchemaError('Structured invocation has an unknown kind or fields.')
    fields = cls.__dataclass_fields__
    if not set(data).issubset({'kind', *fields}):
        raise IRSchemaError('Structured invocation has an unknown kind or fields.')
    kwargs = {}
    for key, f in fields.items():
        if key in data:
            val = data[key]
            if key in {'depends_on', 'inputs', 'outputs', 'extra_inputs'}:
                val = _str_tuple(val, f'{kind}.{key}')
            kwargs[key] = val
        elif f.default is f.default_factory:
            raise IRSchemaError('Structured invocation has an unknown kind or fields.')
    return cls(**kwargs)


@dataclass(frozen=True)
class FunctionProgramExecution:
    function: str
    steps: tuple[ExecutionStep, ...]

    def __post_init__(self):
        _name(self.function, 'FunctionProgramExecution.function')
        object.__setattr__(self, 'steps', tuple(self.steps))
        valid = (
            ProgramInvocation, CallInvocation, LoopInvocation,
            TransferInvocation, HostActionInvocation, GraphCaptureRegion,
        )
        if any(not isinstance(v, valid) for v in self.steps):
            raise IRSchemaError('Structured function steps require typed invocations.')

    def to_data(self):
        return {'function': self.function, 'steps': [step.to_data() for step in self.steps]}


@dataclass(frozen=True)
class ProgramExecution:
    entry: str
    functions: tuple[FunctionProgramExecution, ...]

    def __post_init__(self):
        _name(self.entry, 'ProgramExecution.entry')
        object.__setattr__(self, 'functions', tuple(self.functions))
        if any(not isinstance(v, FunctionProgramExecution) for v in self.functions):
            raise IRSchemaError('Structured execution functions require typed definitions.')
        names = tuple(value.function for value in self.functions)
        if len(names) != len(set(names)) or self.entry not in names:
            raise IRSchemaError('Structured execution requires unique functions and a defined entry.')

    def to_data(self):
        return {'schema': PROGRAM_EXECUTION_SCHEMA, 'entry': self.entry,
                'functions': [value.to_data() for value in self.functions]}

    @classmethod
    def from_data(cls, data):
        if (not isinstance(data, Mapping) or set(data) != {'schema', 'entry', 'functions'}
                or data['schema'] != PROGRAM_EXECUTION_SCHEMA):
            raise IRSchemaError('Unknown structured execution schema or fields.')
        if not isinstance(data['functions'], (tuple, list)):
            raise IRSchemaError('Structured execution functions must be a sequence.')
        functions = []
        for value in data['functions']:
            if (not isinstance(value, Mapping) or set(value) != {'function', 'steps'}
                    or not isinstance(value['steps'], (tuple, list))):
                raise IRSchemaError('Unknown structured function execution fields.')
            functions.append(FunctionProgramExecution(
                _name(value['function'], 'function'),
                tuple(invocation_from_data(step) for step in value['steps']),
            ))
        return cls(_name(data['entry'], 'entry'), tuple(functions))


def loop_invocation(module, node):
    bounds = tuple(module.node_map[value] for value in node.inputs[:3])
    if any(v.op not in {'builtin.scalar_const', 'tir.scalar_const'} for v in bounds):
        raise IRVerificationError('Structured execution requires constant typed For bounds.', node_id=node.id)
    return LoopInvocation(node.id, str(node.attrs['callee']), *(v.attrs['value'] for v in bounds))


def execution_item_identity(function, node):
    return f'{function}.{node.id}_iv' if node.op == 'control.for' else node.id


def verify_execution_dag(
    execution: ProgramExecution,
    *,
    valid_buffers: set[str] | frozenset[str] | None = None,
) -> None:
    from flagmega.ir.schemas.program_execution_verify import verify_execution_dag as _verify

    _verify(execution, valid_buffers=valid_buffers)


def verify_program_execution(module):
    from flagmega.ir.schemas.program_execution_verify import verify_program_execution as _verify

    return _verify(module)
