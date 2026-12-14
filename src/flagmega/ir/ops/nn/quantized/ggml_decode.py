# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed, composable decode primitives for native GGML checkpoints.

These definitions describe operand layouts, precision and state effects. They
have no evaluator/runtime fallback and must be selected by a real backend.
"""
from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.model import DType, RefType, TupleType, effect, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, variadic_input_parameter, op_definition
from flagmega.ir.type_pattern import is_ref, is_tensor

# Original GGML block descriptor: logical values, physical bytes. Native
# activation preparation is explicitly a separate FP32 value in the graph.
ENCODINGS = {'IQ4_XS': (256, 136), 'Q4_K': (256, 144), 'Q5_K': (256, 176),
             'Q6_K': (256, 210), 'Q8_0': (32, 34), 'IQ4_NL': (32, 18)}


def _static(value, dtype=None):
    ty = tensor_of(value)
    if dtype is not None and ty.dtype != DType(dtype):
        raise IRSchemaError(f'Expected {dtype}, got {ty.dtype}')
    if any(not a.is_fixed or a.fixed_value < 1 for a in ty.shape):
        raise IRSchemaError('GGML decode requires fixed positive dimensions')
    return tuple(a.fixed_value for a in ty.shape)


def _expect(node, dtype, shape):
    if _static(node.type, dtype) != tuple(shape):
        raise IRSchemaError(f'Expected {dtype}{shape}, got {node.type}')


def _int(v, lo=1, hi=(1 << 63) - 1):
    if type(v) is not int or not lo <= v <= hi:
        raise IRSchemaError(f'Invalid static decode dimension/parameter {v!r}')
    return v


def _native_weight(node, enc, k, n, e=None):
    if enc in ENCODINGS:
        elements, size = ENCODINGS[enc]
        if k % elements or (e or 1) * n * (k // elements * size) >= 1 << 63:
            raise IRSchemaError('Packed weight requires complete blocks and signed i64 byte addressing')
        row = (n, k // elements * size)
        _expect(node, 'uint8', row if e is None else (e, *row))
    else:
        types = {'F32': 'float32', 'F16': 'float16', 'BF16': 'bfloat16'}
        if enc not in types:
            raise IRSchemaError(f'Unsupported GGML weight encoding: {enc!r}')
        _expect(node, types[enc], (n, k) if e is None else (e, n, k))


def _verify_load_rounding(attrs):
    mode=attrs.get('load_rounding','none')
    if mode not in ('none','bf16') or mode=='bf16' and attrs['encoding']!='BF16':
        raise IRSchemaError('Native input rounding only supports explicit BF16 round-trip on BF16 dots')


@op_definition('nn.ggml_prepare_activation', namespace='nn', functional_name='ggml_prepare_activation',
               display_name='NN.GGMLPrepareActivation')
class PrepareGGMLActivation(OpDefinition):
    x = input_parameter(is_tensor())
    mode = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        shape = _static(xs[0].type, 'float32')
        b = {'q8_0_f16_scale': 32, 'q8_k_signed_max_f32_scale': 256, 'round_bf16': 1}.get(attrs['mode'])
        if len(shape) not in (1, 2) or b is None or shape[-1] % b:
            raise IRSchemaError('Activation preparation requires full groups on the last axis')
        return tensor_type('float32', shape)


@op_definition('nn.ggml_matvec', namespace='nn', functional_name='ggml_matvec', display_name='NN.GGMLMatVec')
class GGMLMatVec(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    encoding = attribute_parameter()
    k = attribute_parameter()
    n = attribute_parameter()
    load_rounding = attribute_parameter(default='none')

    @classmethod
    def ir_attrs(cls, attrs):
        return {k:v for k,v in attrs.items() if k!='load_rounding' or v!='none'}

    @classmethod
    def infer_type(cls, xs, attrs):
        k, n = _int(attrs['k']), _int(attrs['n'])
        _verify_load_rounding(attrs)
        _expect(xs[0], 'float32', (k,))
        _native_weight(xs[1], attrs['encoding'], k, n)
        return tensor_type('float32', (n,))


@op_definition('nn.ggml_routed_matvec', namespace='nn', functional_name='ggml_routed_matvec',
               display_name='NN.GGMLRoutedMatVec')
class GGMLRoutedMatVec(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    ids = input_parameter(is_tensor())
    encoding = attribute_parameter()
    k = attribute_parameter()
    n = attribute_parameter()
    experts = attribute_parameter()
    routes = attribute_parameter()
    distinct_inputs = attribute_parameter(default=False)
    load_rounding = attribute_parameter(default='none')

    @classmethod
    def ir_attrs(cls, attrs):
        return {k:v for k,v in attrs.items() if k!='load_rounding' or v!='none'}

    @classmethod
    def infer_type(cls, xs, attrs):
        k, n, e = (_int(attrs[i]) for i in ('k', 'n', 'experts'))
        _verify_load_rounding(attrs)
        routes = _int(attrs['routes'], 1, e)
        if type(attrs['distinct_inputs']) is not bool:
            raise IRSchemaError('distinct_inputs must be boolean')
        _expect(xs[0], 'float32', (routes, k) if attrs['distinct_inputs'] else (k,))
        _native_weight(xs[1], attrs['encoding'], k, n, e)
        _expect(xs[2], 'int32', (routes,))
        return tensor_type('float32', (routes, n))


@op_definition('nn.ggml_matvec_batch', namespace='nn', functional_name='ggml_matvec_batch',
               display_name='NN.GGMLMatVecBatch')
class GGMLMatVecBatch(GGMLMatVec):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    encoding = attribute_parameter()
    k = attribute_parameter()
    n = attribute_parameter()
    load_rounding = attribute_parameter(default='none')
    packed_activation = attribute_parameter(default='none')

    @classmethod
    def ir_attrs(cls, attrs):
        return {k: v for k, v in super().ir_attrs(attrs).items() if k != 'packed_activation' or v != 'none'}

    @classmethod
    def infer_type(cls, xs, attrs):
        k, n = _int(attrs['k']), _int(attrs['n'])
        _verify_load_rounding(attrs)
        mode = attrs.get('packed_activation', 'none')
        if mode == 'none':
            width, dtype = k, 'float32'
        else:
            group = _prepare_group(mode)
            valid_encodings = ('Q8_0',) if group == 32 else ('Q4_K', 'Q5_K', 'Q6_K', 'IQ4_XS')
            if attrs['encoding'] not in valid_encodings or k % 256 or attrs.get('load_rounding', 'none') != 'none':
                raise IRSchemaError('Packed activation does not match the batched GGML reader.')
            width, dtype = k + k // (16 if group == 32 else 8), 'uint8'
        shape = _static(xs[0].type, dtype)
        if len(shape) != 2 or shape[1] != width:
            raise IRSchemaError('Batched GGML projection expects matching whole x[M,K] rows.')
        _native_weight(xs[1], attrs['encoding'], k, n)
        return tensor_type('float32', (shape[0], n))


@op_definition('nn.ggml_routed_matvec_batch', namespace='nn', functional_name='ggml_routed_matvec_batch',
               display_name='NN.GGMLRoutedMatVecBatch')
class GGMLRoutedMatVecBatch(GGMLRoutedMatVec):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    ids = input_parameter(is_tensor())
    encoding = attribute_parameter()
    k = attribute_parameter()
    n = attribute_parameter()
    experts = attribute_parameter()
    routes = attribute_parameter()
    distinct_inputs = attribute_parameter(default=False)
    load_rounding = attribute_parameter(default='none')
    @classmethod
    def infer_type(cls, xs, attrs):
        k, n, experts = (_int(attrs[i]) for i in ('k', 'n', 'experts'))
        _verify_load_rounding(attrs)
        routes = _int(attrs['routes'], 1, experts)
        shape = _static(xs[0].type, 'float32')
        distinct = attrs['distinct_inputs']
        expected = (routes, k) if distinct else (k,)
        if type(distinct) is not bool or shape[1:] != expected:
            raise IRSchemaError('Batched routed projection expects x[M,K] or x[M,R,K].')
        _native_weight(xs[1], attrs['encoding'], k, n, experts)
        _expect(xs[2], 'int32', (shape[0], routes))
        return tensor_type('float32', (shape[0], routes, n))


@op_definition('nn.ggml_grouped_matvec_batch', namespace='nn', functional_name='ggml_grouped_matvec_batch',
               display_name='NN.GGMLGroupedMatVecBatch')
class GGMLGroupedMatVecBatch(GGMLRoutedMatVecBatch):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    ids = input_parameter(is_tensor())
    expert_table = input_parameter(is_tensor())
    encoding = attribute_parameter()
    k = attribute_parameter()
    n = attribute_parameter()
    experts = attribute_parameter()
    routes = attribute_parameter()
    distinct_inputs = attribute_parameter(default=False)
    load_rounding = attribute_parameter(default='none')

    @classmethod
    def infer_type(cls, xs, attrs):
        result = GGMLRoutedMatVecBatch.infer_type(xs[:3], attrs)
        rows, routes, _ = _static(result, 'float32')
        if rows not in (1, 2, 3, 4) or routes != 8 or attrs['experts'] != 256:
            raise IRSchemaError('Grouped C550 MoE needs at most four tokens, eight routes and 256 experts.')
        if (attrs['encoding'], attrs['distinct_inputs']) not in (('IQ4_XS', False), ('Q4_K', True)):
            raise IRSchemaError('Unsupported grouped MoE weight/activation format.')
        _expect(xs[3], 'int32', (rows * routes, rows + 1))
        return result


@op_definition('nn.ggml_gather_rows', namespace='nn', functional_name='ggml_gather_rows',
               display_name='NN.GGMLGatherRows')
class GGMLGatherRows(OpDefinition):
    ids = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    encoding = attribute_parameter()
    k = attribute_parameter()
    n = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        shape = _static(xs[0].type, 'int32')
        if len(shape) != 1:
            raise IRSchemaError('Native row gather needs a vector of row ids')
        k, n = _int(attrs['k']), _int(attrs['n'])
        _native_weight(xs[1], attrs['encoding'], k, n)
        return tensor_type('float32', (*shape, k))


def _fields(node, expected):
    t = node.type
    if not isinstance(t, RefType) or set(dict(t.fields)) != set(expected):
        raise IRSchemaError(f'Expected state fields {tuple(expected)}')
    for field, (dtype, shape) in expected.items():
        tfield = dict(t.fields)[field]
        if _static(tfield, dtype) != tuple(shape):
            raise IRSchemaError(f'Bad decode state shape: {field}')
    return t


def _vector(node, dtype):
    s = _static(node.type, dtype)
    if len(s) != 1:
        raise IRSchemaError('Expected vector')
    return s[0]


@op_definition('nn.decode_router', namespace='nn', functional_name='decode_router', display_name='NN.DecodeRouter')
class DecodeRouter(OpDefinition):
    logits = input_parameter(is_tensor())
    routes = attribute_parameter()
    minimum_mass = attribute_parameter(default=6.103515625e-5)

    @classmethod
    def infer_type(cls, xs, attrs):
        r = _int(attrs['routes'], 1, _vector(xs[0], 'float32'))
        m = attrs['minimum_mass']
        if isinstance(m, bool) or not isfinite(m) or m <= 0:
            raise IRSchemaError('Router mass floor must be positive')
        return TupleType((tensor_type('int32', (r,)), tensor_type('float32', (r,))))


@op_definition('nn.decode_ngram_hash', namespace='nn', functional_name='decode_ngram_hash',
               display_name='NN.DecodeNgramHash')
class DecodeNgramHash(OpDefinition):
    token = input_parameter(is_tensor())
    history = input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(tokens=MemoryEffect.READ))
    pad = attribute_parameter()
    head_sizes = attribute_parameter()
    head_offsets = attribute_parameter()
    multipliers = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        _expect(xs[0], 'int32', (1,))
        _fields(xs[1], {'tokens': ('int32', (2,)), 'position': ('int32', (1,))})
        sizes, offsets = tuple(attrs['head_sizes']), tuple(attrs['head_offsets'])
        if len(sizes) < 2 or len(sizes) % 2 or len(offsets) != len(sizes) or len(attrs['multipliers']) != 3:
            raise IRSchemaError('Ngram hash needs equal positive bigram/trigram head extents')
        for s, o in zip(sizes, offsets):
            _int(s, 1, (1 << 31) - 1); _int(o, 0, (1 << 31) - 1 - s)
        for x in attrs['multipliers']:
            _int(x)
        _int(attrs['pad'], 0, (1 << 31) - 1)
        return tensor_type('int32', (len(sizes),))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read', 'decode_token_history')


@op_definition('nn.decode_history_advance', namespace='nn', functional_name='decode_history_advance',
               display_name='NN.DecodeHistoryAdvance')
class DecodeHistoryAdvance(OpDefinition):
    token = input_parameter(is_tensor())
    history = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)

    @classmethod
    def infer_type(cls, xs, attrs):
        _expect(xs[0], 'int32', (1,))
        return _fields(xs[1], {'tokens': ('int32', (2,)), 'position': ('int32', (1,))})

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read_write', 'decode_token_history')


@op_definition('nn.decode_history_position', namespace='nn', functional_name='decode_history_position',
               display_name='NN.DecodeHistoryPosition')
class DecodeHistoryPosition(OpDefinition):
    history = input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(position=MemoryEffect.READ))

    @classmethod
    def infer_type(cls, xs, attrs):
        _fields(xs[0], {'tokens': ('int32', (2,)), 'position': ('int32', (1,))})
        return tensor_type('int32', (1,))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read', 'decode_token_history')


@op_definition('nn.decode_shift_conv', namespace='nn', functional_name='decode_shift_conv',
               display_name='NN.DecodeShiftConv')
class DecodeShiftConv(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    layer = input_parameter(is_tensor())
    layers = attribute_parameter()
    width = attribute_parameter()
    taps = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        layers, width, taps = _int(attrs['layers']), _int(attrs['width']), _int(attrs['taps'], 2)
        _expect(xs[3], 'int32', ())
        if _vector(xs[0], 'float32') < width:
            raise IRSchemaError('Shift convolution out of bounds')
        _expect(xs[1], 'float32', (width, taps))
        st = _fields(xs[2], {'convolution': ('float32', (layers, width, taps - 1))})
        return TupleType((tensor_type('float32', (width,)), st))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read_write', 'decode_shift_convolution')


@op_definition('nn.decode_dilated_conv', namespace='nn', functional_name='decode_dilated_conv',
               display_name='NN.DecodeDilatedConv')
class DecodeDilatedConv(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    position = input_parameter(is_tensor())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    dilation = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        w = _vector(xs[0], 'float32')
        shape = _static(xs[1].type, 'float16')
        if len(shape) != 2 or shape[0] != w or shape[1] < 2:
            raise IRSchemaError('Bad dilated convolution weight shape')
        _expect(xs[2], 'int32', (1,))
        st = _fields(xs[3], {'history': ('float32', ((shape[1]-1)*_int(attrs['dilation']), w))})
        return TupleType((tensor_type('float32', (w,)), st))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read_write', 'decode_dilated_convolution')


@op_definition('nn.decode_delta_recurrence', namespace='nn', functional_name='decode_delta_recurrence',
               display_name='NN.DecodeDeltaRecurrence')
class DecodeDeltaRecurrence(OpDefinition):
    qk = input_parameter(is_tensor())
    values = input_parameter(is_tensor())
    beta_alpha = input_parameter(is_tensor())
    a = input_parameter(is_tensor())
    dt = input_parameter(is_tensor())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    layer = input_parameter(is_tensor())
    layers = attribute_parameter()
    heads_qk = attribute_parameter()
    heads_v = attribute_parameter()
    width = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        h, v, d, n = (_int(attrs[k]) for k in ('heads_qk','heads_v','width','layers'))
        _expect(xs[6], 'int32', ())
        if v % h:
            raise IRSchemaError('Value head extent must tile the Q/K heads')
        _expect(xs[0], 'float32', (2*h*d,)); _expect(xs[1], 'float32', ((2*h+v)*d,))
        _expect(xs[2], 'float32', (2*v,)); _expect(xs[3], 'float32', (v,)); _expect(xs[4], 'float32', (v,))
        st = _fields(xs[5], {'matrix': ('float32', (n,v,d,d))})
        return TupleType((tensor_type('float32', (v*d,)), st))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read_write', 'decode_delta_matrix')


def _ring_slots(xs, attrs, start):
    slots = _int(attrs['slots'], 2)
    _int(attrs['row'], 0, slots - 2)
    _expect(xs[start], 'int32', (1,))
    return slots


@op_definition('nn.decode_shift_conv_ring', namespace='nn', functional_name='decode_shift_conv_ring',
               display_name='NN.DecodeShiftConvRing')
class DecodeShiftConvRing(DecodeShiftConv):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    layer = input_parameter(is_tensor())
    layers = attribute_parameter()
    width = attribute_parameter()
    taps = attribute_parameter()
    committed_slot = input_parameter(is_tensor())
    slots = attribute_parameter()
    row = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        slots = _ring_slots(xs, attrs, 4)
        layers, width, taps = _int(attrs['layers']), _int(attrs['width']), _int(attrs['taps'], 2)
        _expect(xs[3], 'int32', ())
        _expect(xs[1], 'float32', (width, taps))
        if _vector(xs[0], 'float32') < width:
            raise IRSchemaError('Ring shift convolution out of bounds')
        st = _fields(xs[2], {'convolution': ('float32', (slots, layers, width, taps - 1))})
        return TupleType((tensor_type('float32', (width,)), st))


@op_definition('nn.decode_delta_recurrence_ring', namespace='nn', functional_name='decode_delta_recurrence_ring',
               display_name='NN.DecodeDeltaRecurrenceRing')
class DecodeDeltaRecurrenceRing(DecodeDeltaRecurrence):
    qk = input_parameter(is_tensor())
    values = input_parameter(is_tensor())
    beta_alpha = input_parameter(is_tensor())
    a = input_parameter(is_tensor())
    dt = input_parameter(is_tensor())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    layer = input_parameter(is_tensor())
    layers = attribute_parameter()
    heads_qk = attribute_parameter()
    heads_v = attribute_parameter()
    width = attribute_parameter()
    committed_slot = input_parameter(is_tensor())
    slots = attribute_parameter()
    row = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        slots = _ring_slots(xs, attrs, 7)
        h, v, d, n = (_int(attrs[k]) for k in ('heads_qk', 'heads_v', 'width', 'layers'))
        _expect(xs[6], 'int32', ())
        if v % h:
            raise IRSchemaError('Value head extent must tile the Q/K heads')
        _expect(xs[0], 'float32', (2*h*d,))
        _expect(xs[1], 'float32', ((2*h+v)*d,))
        _expect(xs[2], 'float32', (2*v,))
        _expect(xs[3], 'float32', (v,))
        _expect(xs[4], 'float32', (v,))
        st = _fields(xs[5], {'matrix': ('float32', (slots, n, v, d, d))})
        return TupleType((tensor_type('float32', (v*d,)), st))


@op_definition('nn.decode_dilated_conv_ring', namespace='nn', functional_name='decode_dilated_conv_ring',
               display_name='NN.DecodeDilatedConvRing')
class DecodeDilatedConvRing(DecodeDilatedConv):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    position = input_parameter(is_tensor())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    dilation = attribute_parameter()
    committed_slot = input_parameter(is_tensor())
    slots = attribute_parameter()
    row = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        slots = _ring_slots(xs, attrs, 4)
        width = _vector(xs[0], 'float32')
        shape = _static(xs[1].type, 'float16')
        if len(shape) != 2 or shape[0] != width or shape[1] < 2:
            raise IRSchemaError('Bad ring dilated convolution weight shape')
        _expect(xs[2], 'int32', (1,))
        st = _fields(xs[3], {'history': ('float32', (slots, (shape[1] - 1) * _int(attrs['dilation']), width))})
        return TupleType((tensor_type('float32', (width,)), st))


@op_definition('nn.decode_ngram_hash_ring', namespace='nn', functional_name='decode_ngram_hash_ring',
               display_name='NN.DecodeNgramHashRing')
class DecodeNgramHashRing(DecodeNgramHash):
    token = input_parameter(is_tensor())
    history = input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(tokens=MemoryEffect.READ))
    pad = attribute_parameter()
    head_sizes = attribute_parameter()
    head_offsets = attribute_parameter()
    multipliers = attribute_parameter()
    committed_slot = input_parameter(is_tensor())
    slots = attribute_parameter()
    row = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        from dataclasses import replace
        slots = _ring_slots(xs, attrs, 2)
        _fields(xs[1], {'tokens': ('int32', (slots, 2)), 'position': ('int32', (1,))})
        state = replace(xs[1], type=RefType(xs[1].type.name, (('tokens', tensor_type('int32', (2,))),
                                                            ('position', tensor_type('int32', (1,))))))
        return super().infer_type((xs[0], state), attrs)


@op_definition('nn.decode_history_advance_ring', namespace='nn', functional_name='decode_history_advance_ring',
               display_name='NN.DecodeHistoryAdvanceRing')
class DecodeHistoryAdvanceRing(DecodeHistoryAdvance):
    token = input_parameter(is_tensor())
    history = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    committed_slot = input_parameter(is_tensor())
    slots = attribute_parameter()
    row = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        slots = _ring_slots(xs, attrs, 2)
        _expect(xs[0], 'int32', (1,))
        return _fields(xs[1], {'tokens': ('int32', (slots, 2)), 'position': ('int32', (1,))})


@op_definition('nn.decode_control_read', namespace='nn', functional_name='decode_control_read',
               display_name='NN.DecodeControlRead')
class DecodeControlRead(OpDefinition):
    control = input_parameter(is_ref(), memory_effect=MemoryEffect.READ)

    @classmethod
    def infer_type(cls, xs, attrs):
        _fields(xs[0], {'committed_slot': ('int32', (1,)), 'position': ('int32', (1,))})
        return TupleType((tensor_type('int32', (1,)), tensor_type('int32', (1,))))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read', 'decode_speculative_control')


@op_definition('nn.decode_speculative_commit', namespace='nn', functional_name='decode_speculative_commit',
               display_name='NN.DecodeSpeculativeCommit')
class DecodeSpeculativeCommit(OpDefinition):
    draft = input_parameter(is_tensor())
    targets = input_parameter(is_tensor())
    position = input_parameter(is_tensor())
    budget = input_parameter(is_tensor())
    control = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    slots = attribute_parameter()
    capacity = attribute_parameter()
    eos = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        d = _vector(xs[0], 'int32')
        _expect(xs[1], 'int32', (d + 1,))
        _expect(xs[2], 'int32', (1,))
        _expect(xs[3], 'int32', (1,))
        _int(attrs['capacity'])
        _int(attrs['slots'], d + 2)
        _int(attrs['eos'], 0, (1 << 31) - 1)
        control = _fields(xs[4], {'committed_slot': ('int32', (1,)), 'position': ('int32', (1,))})
        return TupleType((tensor_type('int32', (d + 1,)), tensor_type('int32', (1,)), control))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read_write', 'decode_speculative_control')


@op_definition('nn.decode_speculative_feedback', namespace='nn', functional_name='decode_speculative_feedback',
               display_name='NN.DecodeSpeculativeFeedback')
class DecodeSpeculativeFeedback(OpDefinition):
    emitted = input_parameter(is_tensor())
    count = input_parameter(is_tensor())
    hiddens = input_parameter(is_tensor())
    position = input_parameter(is_tensor())
    feedback = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)

    @classmethod
    def infer_type(cls, xs, attrs):
        rows = _vector(xs[0], 'int32')
        _expect(xs[1], 'int32', (1,))
        _expect(xs[3], 'int32', (1,))
        hidden = _static(xs[2].type, 'float32')
        if len(hidden) != 2 or hidden[0] != rows:
            raise IRSchemaError('Speculative feedback expects one hidden row per verifier row.')
        state = _fields(xs[4], {'token': ('int32', (1,)), 'hidden': ('float32', (hidden[1],))})
        return TupleType((tensor_type('int32', (rows,)), state))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read_write', 'decode_speculative_feedback')


@op_definition('nn.decode_speculative_seed', namespace='nn', functional_name='decode_speculative_seed',
               display_name='NN.DecodeSpeculativeSeed')
class DecodeSpeculativeSeed(OpDefinition):
    feedback = input_parameter(is_ref(), memory_effect=MemoryEffect.READ)
    token_override = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, xs, attrs):
        _expect(xs[1], 'int32', (1,))
        state = xs[0].type
        fields = dict(state.fields)
        if set(fields) != {'token', 'hidden'} or _static(fields['token'], 'int32') != (1,):
            raise IRSchemaError('Speculative seed requires token and hidden feedback fields.')
        shape = _static(fields['hidden'], 'float32')
        if len(shape) != 1:
            raise IRSchemaError('Speculative seed hidden state is one vector.')
        return TupleType((fields['token'], fields['hidden']))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read', 'decode_speculative_feedback')


@op_definition('nn.decode_pooled_index_write', namespace='nn', functional_name='decode_pooled_index_write',
               display_name='NN.DecodePooledIndexWrite')
class DecodePooledIndexWrite(OpDefinition):
    raw = input_parameter(is_tensor())
    norm = input_parameter(is_tensor())
    position = input_parameter(is_tensor())
    pages = input_parameter(is_tensor())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    layer = input_parameter(is_tensor())
    layers = attribute_parameter()
    page_size = attribute_parameter()
    pool_size = attribute_parameter()
    rotary = attribute_parameter()
    theta = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        n, w = _int(attrs['layers']), _vector(xs[0], 'float32')
        _expect(xs[5], 'int32', ())
        p = _vector(xs[3], 'int32') * _int(attrs['page_size'])
        if (attrs['page_size'] % _int(attrs['pool_size']) or _int(attrs['rotary']) > w or attrs['rotary'] % 2
                or isinstance(attrs['theta'],bool) or not isfinite(attrs['theta']) or attrs['theta'] <= 0):
            raise IRSchemaError('Invalid pool/page/rotary extent or base')
        _expect(xs[1], 'float32', (w,)); _expect(xs[2], 'int32', (1,))
        return _fields(xs[4], {k: ('float16', (n,p,w)) for k in ('raw','pool')})

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read_write', 'decode_pooled_index')


@op_definition('nn.decode_pooled_index_score', namespace='nn', functional_name='decode_pooled_index_score',
               display_name='NN.DecodePooledIndexScore')
class DecodePooledIndexScore(OpDefinition):
    query = input_parameter(is_tensor())
    position = input_parameter(is_tensor())
    pages = input_parameter(is_tensor())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(pool=MemoryEffect.READ))
    layer = input_parameter(is_tensor())
    layers = attribute_parameter()
    page_size = attribute_parameter()
    pool_size = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        shape = _static(xs[0].type, 'float32')
        if len(shape) != 2:
            raise IRSchemaError('Index query requires heads × width')
        n, w = _int(attrs['layers']), shape[-1]
        _expect(xs[4], 'int32', ()); _expect(xs[1], 'int32', (1,))
        p = _vector(xs[2], 'int32') * _int(attrs['page_size'])
        pool = _int(attrs['pool_size'])
        if attrs['page_size'] % pool:
            raise IRSchemaError('Index pools must divide a page')
        _fields(xs[3], {k: ('float16', (n,p,w)) for k in ('raw','pool')})
        return tensor_type('float32', (p//pool,))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read', 'decode_pooled_index')


@op_definition('nn.decode_pool_selection', namespace='nn', functional_name='decode_pool_selection',
               display_name='NN.DecodePoolSelection')
class DecodePoolSelection(OpDefinition):
    scores = input_parameter(is_tensor())
    position = input_parameter(is_tensor())
    pool_size = attribute_parameter()
    budget_pools = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        p = _vector(xs[0], 'float32'); _expect(xs[1], 'int32', (1,))
        _int(attrs['pool_size']); _int(attrs['budget_pools'])
        return tensor_type('bool', (p,))


@op_definition('nn.decode_paged_kv_write', namespace='nn', functional_name='decode_paged_kv_write',
               display_name='NN.DecodePagedKVWrite')
class DecodePagedKVWrite(OpDefinition):
    key = input_parameter(is_tensor())
    value = input_parameter(is_tensor())
    position = input_parameter(is_tensor())
    pages = input_parameter(is_tensor())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    layer = input_parameter(is_tensor())
    layers = attribute_parameter()
    page_size = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        h, w = _static(xs[0].type, 'float32'); _expect(xs[1], 'float32', (h,w)); _expect(xs[2], 'int32', (1,))
        n = _int(attrs['layers']); _expect(xs[5], 'int32', ())
        p = _vector(xs[3], 'int32') * _int(attrs['page_size'])
        return _fields(xs[4], {k: ('float16', (n,p,h,w)) for k in ('key','value')})

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read_write', 'decode_paged_kv')


@op_definition('nn.decode_sparse_paged_attention', namespace='nn', functional_name='decode_sparse_paged_attention',
               display_name='NN.DecodeSparsePagedAttention')
class DecodeSparsePagedAttention(OpDefinition):
    query = input_parameter(is_tensor())
    keep_pools = input_parameter(is_tensor())
    position = input_parameter(is_tensor())
    pages = input_parameter(is_tensor())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ)
    layer = input_parameter(is_tensor())
    layers = attribute_parameter()
    page_size = attribute_parameter()
    pool_size = attribute_parameter()
    kv_heads = attribute_parameter()
    ordered_pool_walk = attribute_parameter(default=False)

    @classmethod
    def ir_attrs(cls, attrs):
        return {k: v for k, v in attrs.items() if k != 'ordered_pool_walk' or v}

    @classmethod
    def infer_type(cls, xs, attrs):
        h, w = _static(xs[0].type, 'float32'); _expect(xs[2], 'int32', (1,))
        n = _int(attrs['layers']); _expect(xs[5], 'int32', ())
        kv = _int(attrs['kv_heads']); p = _vector(xs[3], 'int32') * _int(attrs['page_size'])
        pool = _int(attrs['pool_size'])
        if h % kv or attrs['page_size'] % pool:
            raise IRSchemaError('Sparse attention needs whole grouped heads and whole pools in a page')
        if attrs.get('ordered_pool_walk'):
            from flagmega.passes.ordered_pool_walk import prove
            prove(attrs, [x.type for x in xs])
        _expect(xs[1], 'bool', (p//pool,))
        _fields(xs[4], {k: ('float16', (n,p,kv,w)) for k in ('key','value')})
        return tensor_type('float32', (h,w))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read', 'decode_paged_kv')


@op_definition('nn.decode_position_rope', namespace='nn', functional_name='decode_position_rope',
               display_name='NN.DecodePositionRoPE')
class DecodePositionRoPE(OpDefinition):
    x = input_parameter(is_tensor())
    position = input_parameter(is_tensor())
    rotary = attribute_parameter()
    theta = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        h, w = _static(xs[0].type, 'float32'); _expect(xs[1], 'int32', (1,))
        if _int(attrs['rotary'], 2, w) % 2 or not isfinite(attrs['theta']) or attrs['theta'] <= 0:
            raise IRSchemaError('Bad partial text RoPE extent/base')
        return tensor_type('float32', (h,w))


@op_definition('nn.decode_grouped_rms', namespace='nn', functional_name='decode_grouped_rms',
               display_name='NN.DecodeGroupedRMS')
class DecodeGroupedRMS(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    epsilon = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        shape = _static(xs[0].type, 'float32')
        if len(shape) != 2 or _static(xs[1].type, 'float32') not in (shape,shape[1:]):
            raise IRSchemaError('Grouped RMS uses a matrix with per-group or shared gamma')
        if isinstance(attrs['epsilon'], bool) or not isfinite(attrs['epsilon']) or attrs['epsilon'] <= 0:
            raise IRSchemaError('Grouped RMS epsilon must be positive')
        return tensor_type('float32', shape)


@op_definition('nn.decode_ple_gate', namespace='nn', functional_name='decode_ple_gate',
               display_name='NN.DecodePLEGate')
class DecodePLEGate(OpDefinition):
    query = input_parameter(is_tensor())
    key = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, xs, attrs):
        q = _static(xs[0].type, 'float32')
        if len(q) != 2 or q != _static(xs[1].type, 'float32'):
            raise IRSchemaError('PLE gating requires matched group × width inputs')
        return tensor_type('float32', (q[0],))


@op_definition('nn.decode_gdn_normalize', namespace='nn', functional_name='decode_gdn_normalize',
               display_name='NN.DecodeGDNNormalize')
class DecodeGDNNormalize(OpDefinition):
    x = input_parameter(is_tensor())
    epsilon = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        shape = _static(xs[0].type, 'float32')
        if len(shape) != 2 or isinstance(attrs['epsilon'], bool) or not isfinite(attrs['epsilon']) or attrs['epsilon'] <= 0:
            raise IRSchemaError('GDN normalization needs an explicit positive epsilon and heads × width')
        return tensor_type('float32', shape)


@op_definition('nn.decode_route_weighted_sum', namespace='nn', functional_name='decode_route_weighted_sum',
               display_name='NN.DecodeRouteWeightedSum')
class DecodeRouteWeightedSum(OpDefinition):
    x = input_parameter(is_tensor())
    probability = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, xs, attrs):
        r, n = _static(xs[0].type, 'float32')
        _expect(xs[1], 'float32', (r,))
        return tensor_type('float32', (n,))

def _positive_epsilon(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise IRSchemaError('Decode scale floor and epsilon must be finite positive numbers.')


@op_definition('nn.decode_hc_norm_batch', namespace='nn', functional_name='decode_hc_norm_batch', display_name='NN.DecodeHCNormBatch')
class DecodeHCNormBatch(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    epsilon = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, streams, hidden = _static(xs[0].type, 'float32')
        _expect(xs[1], 'float32', (streams, hidden))
        _positive_epsilon(attrs['epsilon'])
        return tensor_type('float32', (rows, streams, hidden))


@op_definition('nn.decode_hc_low_inject_batch', namespace='nn', functional_name='decode_hc_low_inject_batch', display_name='NN.DecodeHCLowInjectBatch')
class DecodeHCLowInjectBatch(OpDefinition):
    x = input_parameter(is_tensor())
    rank = attribute_parameter()
    streams = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, columns = _static(xs[0].type, 'float32')
        rank, streams = _int(attrs['rank']), _int(attrs['streams'])
        if columns != rank + streams:
            raise IRSchemaError('HC down output must contain the low-rank and injection columns.')
        return TupleType((tensor_type('float32', (rows, rank)), tensor_type('float32', (rows, streams))))


@op_definition('nn.decode_hc_collapse_batch', namespace='nn', functional_name='decode_hc_collapse_batch', display_name='NN.DecodeHCCollapseBatch')
class DecodeHCCollapseBatch(OpDefinition):
    x = input_parameter(is_tensor())
    gate = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, streams, hidden = _static(xs[0].type, 'float32')
        _expect(xs[1], 'float32', (rows, streams * hidden))
        return tensor_type('float32', (rows, hidden))


@op_definition('nn.decode_hc_add_batch', namespace='nn', functional_name='decode_hc_add_batch', display_name='NN.DecodeHCAddBatch')
class DecodeHCAddBatch(OpDefinition):
    x = input_parameter(is_tensor())
    update = input_parameter(is_tensor())
    inject = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, streams, hidden = _static(xs[0].type, 'float32')
        _expect(xs[1], 'float32', (rows, hidden))
        _expect(xs[2], 'float32', (rows, streams))
        return tensor_type('float32', (rows, streams, hidden))


@op_definition('nn.decode_router_batch', namespace='nn', functional_name='decode_router_batch', display_name='NN.DecodeRouterBatch')
class DecodeRouterBatch(OpDefinition):
    logits = input_parameter(is_tensor())
    routes = attribute_parameter()
    minimum_mass = attribute_parameter(default=6.103515625e-5)
    emit_expert_table = attribute_parameter(default=False)
    fast_topk = attribute_parameter(default=False)

    @classmethod
    def ir_attrs(cls, attrs):
        return {key: value for key, value in attrs.items() if key not in ("fast_topk", "emit_expert_table") or value}

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, experts = _static(xs[0].type, 'float32')
        routes = _int(attrs['routes'], 1, experts)
        _positive_epsilon(attrs['minimum_mass'])
        shape = (rows, routes)
        fields = (tensor_type('int32', shape), tensor_type('float32', shape))
        if attrs.get('emit_expert_table', False):
            if rows not in (1, 2, 3, 4) or experts != 256 or routes != 8:
                raise IRSchemaError('Invalid expert table geometry.')
            fields += (tensor_type('int32', (rows * routes, rows + 1)),)
        return TupleType(fields)


@op_definition('nn.decode_router_gemv_topk_batch', namespace='nn',
               functional_name='decode_router_gemv_topk_batch', display_name='NN.DecodeRouterGemvTopKBatch')
class DecodeRouterGemvTopKBatch(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    routes = attribute_parameter()
    minimum_mass = attribute_parameter(default=6.103515625e-5)
    emit_expert_table = attribute_parameter(default=True)

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, width = _static(xs[0].type, 'float32')
        if width != 2048 or rows not in (1, 2, 3, 4) or attrs['routes'] != 8:
            raise IRSchemaError('Fused router requires up to four 2048-wide input rows and eight routes.')
        _expect(xs[1], 'float32', (256, 2048))
        _positive_epsilon(attrs['minimum_mass'])
        fields = (tensor_type('int32', (rows, 8)), tensor_type('float32', (rows, 8)))
        if attrs['emit_expert_table']:
            fields += (tensor_type('int32', (rows * 8, rows + 1)),)
        return TupleType(fields)


@op_definition('nn.decode_moe_combine_batch', namespace='nn', functional_name='decode_moe_combine_batch', display_name='NN.DecodeMoECombineBatch')
class DecodeMoECombineBatch(OpDefinition):
    x = input_parameter(is_tensor())
    probability = input_parameter(is_tensor())
    shared = input_parameter(is_tensor())
    shared_gate = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, routes, hidden = _static(xs[0].type, 'float32')
        _expect(xs[1], 'float32', (rows, routes))
        _expect(xs[2], 'float32', (rows, hidden))
        _expect(xs[3], 'float32', (rows, 1))
        return tensor_type('float32', (rows, hidden))


@op_definition('nn.decode_shift_conv_ring_batch', namespace='nn', functional_name='decode_shift_conv_ring_batch', display_name='NN.DecodeShiftConvRingBatch')
class DecodeShiftConvRingBatch(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    layer = input_parameter(is_tensor())
    committed_slot = input_parameter(is_tensor())
    slots = attribute_parameter()
    layers = attribute_parameter()
    width = attribute_parameter()
    taps = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, columns = _static(xs[0].type, 'float32')
        slots = _int(attrs['slots'], rows + 1)
        layers, width, taps = (_int(attrs[key]) for key in ('layers', 'width', 'taps'))
        if columns < width or taps < 2:
            raise IRSchemaError('Batched shift convolution requires enough input columns and at least two taps.')
        _expect(xs[1], 'float32', (width, taps))
        _expect(xs[3], 'int32', ())
        _expect(xs[4], 'int32', (1,))
        state = _fields(xs[2], {'convolution': ('float32', (slots, layers, width, taps - 1))})
        return TupleType((tensor_type('float32', (rows, width)), state))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read_write', 'decode_shift_convolution')


@op_definition('nn.decode_delta_recurrence_ring_batch', namespace='nn', functional_name='decode_delta_recurrence_ring_batch', display_name='NN.DecodeDeltaRecurrenceRingBatch')
class DecodeDeltaRecurrenceRingBatch(OpDefinition):
    qk = input_parameter(is_tensor())
    values = input_parameter(is_tensor())
    beta_alpha = input_parameter(is_tensor())
    a = input_parameter(is_tensor())
    dt = input_parameter(is_tensor())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    layer = input_parameter(is_tensor())
    committed_slot = input_parameter(is_tensor())
    slots = attribute_parameter()
    layers = attribute_parameter()
    heads_qk = attribute_parameter()
    heads_v = attribute_parameter()
    width = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, qk_width = _static(xs[0].type, 'float32')
        slots = _int(attrs['slots'], rows + 1)
        h, v, d, layers = (_int(attrs[key]) for key in ('heads_qk', 'heads_v', 'width', 'layers'))
        if qk_width != 2 * h * d or v % h:
            raise IRSchemaError('Batched delta recurrence has invalid query/key or value heads.')
        _expect(xs[1], 'float32', (rows, (2 * h + v) * d))
        _expect(xs[2], 'float32', (rows, 2 * v))
        _expect(xs[3], 'float32', (v,))
        _expect(xs[4], 'float32', (v,))
        _expect(xs[6], 'int32', ())
        _expect(xs[7], 'int32', (1,))
        state = _fields(xs[5], {'matrix': ('float32', (slots, layers, v, d, d))})
        return TupleType((tensor_type('float32', (rows, v * d)), state))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read_write', 'decode_delta_matrix')


@op_definition('nn.decode_gdn_gated_rms_batch', namespace='nn', functional_name='decode_gdn_gated_rms_batch', display_name='NN.DecodeGDNGatedRMSBatch')
class DecodeGDNGatedRMSBatch(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    qkvz = input_parameter(is_tensor())
    heads = attribute_parameter()
    epsilon = attribute_parameter()
    gate_offset = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, columns = _static(xs[0].type, 'float32')
        heads = _int(attrs['heads'])
        offset = _int(attrs['gate_offset'], 0)
        qrows, qcolumns = _static(xs[2].type, 'float32')
        if columns % heads or rows != qrows or offset + columns > qcolumns:
            raise IRSchemaError('Batched GDN gate does not cover the normalized head rows.')
        _expect(xs[1], 'float32', (columns // heads,))
        _positive_epsilon(attrs['epsilon'])
        return tensor_type('float32', (rows, columns))

@op_definition('nn.decode_gdn_normalize_batch', namespace='nn', functional_name='decode_gdn_normalize_batch',
               display_name='NN.DecodeGDNNormalizeBatch')
class DecodeGDNNormalizeBatch(OpDefinition):
    x = input_parameter(is_tensor())
    epsilon = attribute_parameter()
    width = attribute_parameter()
    heads = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, columns = _static(xs[0].type, 'float32')
        prefix = _int(attrs['width']) * _int(attrs['heads'])
        if prefix > columns:
            raise IRSchemaError('Batched GDN normalization prefix exceeds input width.')
        _positive_epsilon(attrs['epsilon'])
        return tensor_type('float32', (rows, prefix))


def _batch_qsa_geometry(positions, pages, layer, attrs):
    rows = _vector(positions, 'int32')
    n = _int(attrs['layers'])
    page_size = _int(attrs['page_size'])
    pools = _int(attrs['pool_size'])
    capacity = _vector(pages, 'int32') * page_size
    _expect(layer, 'int32', ())
    if pools != 4 or page_size % pools:
        raise IRSchemaError('Batched QSA requires Pool-4 aligned pages.')
    return rows, n, capacity


@op_definition('nn.decode_shift_conv_norm_ring_batch', namespace='nn', functional_name='decode_shift_conv_norm_ring_batch',
               display_name='NN.DecodeShiftConvNormRingBatch')
class DecodeShiftConvNormRingBatch(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    layer = input_parameter(is_tensor())
    committed_slot = input_parameter(is_tensor())
    slots = attribute_parameter()
    layers = attribute_parameter()
    width = attribute_parameter()
    taps = attribute_parameter()
    heads = attribute_parameter()
    head_width = attribute_parameter()
    epsilon = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        conv, state = DecodeShiftConvRingBatch.infer_type(xs, attrs).fields
        count, width = _int(attrs['heads']), _int(attrs['head_width'])
        _positive_epsilon(attrs['epsilon'])
        if attrs['width'] % width or count * width > attrs['width']:
            raise IRSchemaError('GDN convolution-normalization requires complete head tiles.')
        norm = tensor_type('float32', (_static(conv, 'float32')[0], count * width))
        return TupleType((conv, norm, state))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read_write', 'decode_shift_convolution')


@op_definition('nn.decode_qsa_all_visible_pools', namespace='nn', functional_name='decode_qsa_all_visible_pools',
               display_name='NN.DecodeQSAAllVisiblePools')
class DecodeQSAAllVisiblePools(OpDefinition):
    positions = input_parameter(is_tensor())
    pools = attribute_parameter()
    pool_size = attribute_parameter()
    budget_pools = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        rows = _vector(xs[0], 'int32')
        pools = _int(attrs['pools'], 1, _int(attrs['budget_pools']))
        _int(attrs['pool_size'])
        return tensor_type('bool', (rows, pools))


@op_definition('nn.decode_qsa_qkv_rope_kv_batch', namespace='nn', functional_name='decode_qsa_qkv_rope_kv_batch',
               display_name='NN.DecodeQSAQKVRopeKVBatch')
class DecodeQSAQKVRopeKVBatch(OpDefinition):
    raw = input_parameter(is_tensor())
    index_query = input_parameter(is_tensor())
    query_gate = input_parameter(is_tensor())
    key = input_parameter(is_tensor())
    value = input_parameter(is_tensor())
    index_key_norm = input_parameter(is_tensor())
    index_query_norm = input_parameter(is_tensor())
    query_norm = input_parameter(is_tensor())
    key_norm = input_parameter(is_tensor())
    positions = input_parameter(is_tensor())
    pages = input_parameter(is_tensor())
    index_state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    kv_state = input_parameter(is_ref(), memory_effect=MemoryEffect.WRITE)
    layer = input_parameter(is_tensor())
    layers = attribute_parameter()
    page_size = attribute_parameter()
    pool_size = attribute_parameter()
    rotary = attribute_parameter()
    theta = attribute_parameter()
    epsilon = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, n, capacity = _batch_qsa_geometry(xs[9], xs[10], xs[13], attrs)
        raw_rows, index_width = _static(xs[0].type, 'float32')
        iq_rows, iq_columns = _static(xs[1].type, 'float32')
        q_rows, qg_columns = _static(xs[2].type, 'float32')
        width = _vector(xs[7], 'float32')
        key_rows, key_columns = _static(xs[3].type, 'float32')
        if (any(r != rows for r in (raw_rows, iq_rows, q_rows, key_rows)) or iq_columns % index_width
                or qg_columns % (2 * width) or key_columns % width or qg_columns // 2 % key_columns):
            raise IRSchemaError('Inconsistent batched QSA head dimensions.')
        rotary = _int(attrs['rotary'], 2, min(index_width, width))
        if rotary % 2:
            raise IRSchemaError('Rotary width must be even.')
        _positive_epsilon(attrs['theta'])
        _positive_epsilon(attrs['epsilon'])
        _expect(xs[4], 'float32', (rows, key_columns))
        _expect(xs[5], 'float32', (index_width,))
        _expect(xs[6], 'float32', (index_width,))
        _expect(xs[8], 'float32', (width,))
        idx = _fields(xs[11], {k: ('float16', (n, capacity, index_width)) for k in ('raw', 'pool')})
        kv = _fields(xs[12], {k: ('float16', (n, capacity, key_columns // width, width)) for k in ('key', 'value')})
        return TupleType((tensor_type('float32', (rows, iq_columns)), tensor_type('float32', (rows, qg_columns // 2)), idx, kv))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read_write', 'decode_qsa_index_kv')


@op_definition('nn.decode_qsa_cache_write_batch', namespace='nn', functional_name='decode_qsa_cache_write_batch',
               display_name='NN.DecodeQSACacheWriteBatch')
class DecodeQSACacheWriteBatch(OpDefinition):
    raw = input_parameter(is_tensor())
    key = input_parameter(is_tensor())
    value = input_parameter(is_tensor())
    index_key_norm = input_parameter(is_tensor())
    key_norm = input_parameter(is_tensor())
    positions = input_parameter(is_tensor())
    pages = input_parameter(is_tensor())
    index_state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    kv_state = input_parameter(is_ref(), memory_effect=MemoryEffect.WRITE)
    layer = input_parameter(is_tensor())
    layers = attribute_parameter()
    page_size = attribute_parameter()
    pool_size = attribute_parameter()
    rotary = attribute_parameter()
    theta = attribute_parameter()
    epsilon = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, layers, capacity = _batch_qsa_geometry(xs[5], xs[6], xs[9], attrs)
        rr, index_width = _static(xs[0].type, 'float32')
        kr, columns = _static(xs[1].type, 'float32')
        width = _vector(xs[4], 'float32')
        if rr != rows or kr != rows or columns % width:
            raise IRSchemaError('Batched cache writer projection dimensions differ.')
        if _int(attrs['rotary'], 2, min(width, index_width)) % 2:
            raise IRSchemaError('Cache writer rotary width must be even.')
        _positive_epsilon(attrs['theta'])
        _positive_epsilon(attrs['epsilon'])
        _expect(xs[2], 'float32', (rows, columns))
        _expect(xs[3], 'float32', (index_width,))
        idx = _fields(xs[7], {k: ('float16', (layers, capacity, index_width)) for k in ('raw', 'pool')})
        kv = _fields(xs[8], {k: ('float16', (layers, capacity, columns // width, width)) for k in ('key', 'value')})
        return TupleType((idx, kv))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read_write', 'decode_qsa_index_kv')


@op_definition('nn.decode_qsa_pool_score_batch', namespace='nn', functional_name='decode_qsa_pool_score_batch',
               display_name='NN.DecodeQSAPoolScoreBatch')
class DecodeQSAPoolScoreBatch(OpDefinition):
    x = input_parameter(is_tensor())
    positions = input_parameter(is_tensor())
    pages = input_parameter(is_tensor())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(pool=MemoryEffect.READ))
    layer = input_parameter(is_tensor())
    layers = attribute_parameter()
    page_size = attribute_parameter()
    pool_size = attribute_parameter()
    width = attribute_parameter()
    budget_pools = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, n, capacity = _batch_qsa_geometry(xs[1], xs[2], xs[4], attrs)
        batch, columns = _static(xs[0].type, 'float32')
        width = _int(attrs['width'])
        _int(attrs['budget_pools'])
        if batch != rows or columns % width:
            raise IRSchemaError('Index query must tile heads of the pool width.')
        _fields(xs[3], {k: ('float16', (n, capacity, width)) for k in ('raw', 'pool')})
        return tensor_type('float32', (rows, capacity // attrs['pool_size']))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read', 'decode_pooled_index')


@op_definition('nn.decode_qsa_pool_select_batch', namespace='nn', functional_name='decode_qsa_pool_select_batch',
               display_name='NN.DecodeQSAPoolSelectBatch')
class DecodeQSAPoolSelectBatch(OpDefinition):
    x = input_parameter(is_tensor())
    positions = input_parameter(is_tensor())
    pool_size = attribute_parameter()
    budget_pools = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, pools = _static(xs[0].type, 'float32')
        _expect(xs[1], 'int32', (rows,))
        _int(attrs['pool_size'])
        _int(attrs['budget_pools'])
        return tensor_type('bool', (rows, pools))


@op_definition('nn.decode_qsa_sparse_attend_gate_batch', namespace='nn', functional_name='decode_qsa_sparse_attend_gate_batch',
               display_name='NN.DecodeQSASparseAttendGateBatch')
class DecodeQSASparseAttendGateBatch(OpDefinition):
    query = input_parameter(is_tensor())
    query_gate = input_parameter(is_tensor())
    keep = input_parameter(is_tensor())
    positions = input_parameter(is_tensor())
    pages = input_parameter(is_tensor())
    kv_state = input_parameter(is_ref(), memory_effect=MemoryEffect.READ)
    layer = input_parameter(is_tensor())
    layers = attribute_parameter()
    page_size = attribute_parameter()
    pool_size = attribute_parameter()
    kv_heads = attribute_parameter()
    width = attribute_parameter()
    compact_mode = attribute_parameter(default='none')
    all_visible = attribute_parameter(default=False)

    @classmethod
    def ir_attrs(cls, attrs):
        return {k: v for k, v in attrs.items() if not ((k == 'compact_mode' and v == 'none') or (k == 'all_visible' and v is False))}

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, n, capacity = _batch_qsa_geometry(xs[3], xs[4], xs[6], attrs)
        batch, columns = _static(xs[0].type, 'float32')
        kv, width = _int(attrs['kv_heads']), _int(attrs['width'])
        if batch != rows or columns % (kv * width):
            raise IRSchemaError('QSA sparse query requires whole grouped heads.')
        _expect(xs[1], 'float32', (rows, columns * 2))
        all_visible = attrs.get('all_visible', False)
        if type(all_visible) is not bool:
            raise IRSchemaError('QSA all-visible selection requires a boolean.')
        if all_visible:
            if xs[2].id != xs[3].id or capacity // attrs['pool_size'] > 512:
                raise IRSchemaError('QSA implicit all-visible selection exceeds the exact pool budget.')
        else:
            _expect(xs[2], 'bool', (rows, capacity // attrs['pool_size']))
        _fields(xs[5], {k: ('float16', (n, capacity, kv, width)) for k in ('key', 'value')})
        mode = attrs.get('compact_mode', 'none')
        if mode != 'none':
            group = _prepare_group(mode)
            if width % group or width & (width - 1) or columns % 256:
                raise IRSchemaError('QSA compact activation requires whole quantization groups per head.')
            return tensor_type('uint8', (rows, columns + columns // (16 if group == 32 else 8)))
        return tensor_type('float32', (rows, columns))

    @classmethod
    def infer_effect(cls, xs, attrs):
        return effect('read', 'decode_paged_kv')


def _prepare_group(mode):
    groups = {'q8_0_f16_scale': 32, 'q8_k_signed_max_f32_scale': 256}
    if not isinstance(mode, str) or mode not in groups:
        raise IRSchemaError('Fused producer requires a GGML activation quantization mode.')
    return groups[mode]


@op_definition('nn.decode_hc_norm_prepare_batch', namespace='nn', functional_name='decode_hc_norm_prepare_batch',
               display_name='NN.DecodeHCNormPrepareBatch')
class DecodeHCNormPrepareBatch(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    epsilon = attribute_parameter()
    mode = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        norm = DecodeHCNormBatch.infer_type(xs, attrs)
        rows, streams, hidden = _static(norm, 'float32')
        if hidden % _prepare_group(attrs['mode']):
            raise IRSchemaError('Fused HC prepare cannot span a stream boundary.')
        return TupleType((norm, tensor_type('float32', (rows, streams * hidden))))


@op_definition('nn.decode_hc_down_low_prepare_batch', namespace='nn', functional_name='decode_hc_down_low_prepare_batch',
               display_name='NN.DecodeHCDownLowPrepareBatch')
class DecodeHCDownLowPrepareBatch(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    encoding = attribute_parameter()
    k = attribute_parameter()
    n = attribute_parameter()
    rank = attribute_parameter()
    streams = attribute_parameter()
    mode = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        batch, width = _static(xs[0].type, 'float32')
        n, streams = attrs['n'], attrs['streams']
        if width != 8192 or attrs['k'] != width or attrs['rank'] != 256 or streams not in (0, 4) or n != 256 + streams:
            raise IRSchemaError('Unsupported owned HC down geometry.')
        if attrs['encoding'] not in ('Q8_0', 'Q5_K') or attrs['mode'] not in ('q8_0_f16_scale', 'q8_k_signed_max_f32_scale'):
            raise IRSchemaError('Unsupported owned HC down encoding or epilogue.')
        _native_weight(xs[1], attrs['encoding'], width, n)
        low = tensor_type('float32', (batch, 256))
        return TupleType((low, tensor_type('float32', (batch, streams)))) if streams else low


@op_definition('nn.decode_hc_up_collapse_prepare_batch', namespace='nn', functional_name='decode_hc_up_collapse_prepare_batch',
               display_name='NN.DecodeHCUpCollapsePrepareBatch')
class DecodeHCUpCollapsePrepareBatch(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    norm = input_parameter(is_tensor())
    encoding = attribute_parameter()
    k = attribute_parameter()
    n = attribute_parameter()
    modes = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        batch, width = _static(xs[0].type, 'float32')
        if width != 256 or attrs['k'] != width or attrs['n'] != 8192 or attrs['encoding'] not in ('Q5_K', 'Q6_K'):
            raise IRSchemaError('Unsupported owned HC up geometry.')
        _native_weight(xs[1], attrs['encoding'], width, 8192)
        _expect(xs[2], 'float32', (batch, 4, 2048))
        if not attrs['modes'] or any(mode not in ('none', 'round_bf16', 'q8_0_f16_scale', 'q8_k_signed_max_f32_scale') for mode in attrs['modes']):
            raise IRSchemaError('Invalid owned HC collapse modes.')
        fields = tuple(tensor_type('float32', (batch, 2048)) for _ in attrs['modes'])
        return fields[0] if len(fields) == 1 else TupleType(fields)


@op_definition('nn.decode_hc_low_up_collapse_prepare_batch', namespace='nn',
               functional_name='decode_hc_low_up_collapse_prepare_batch', display_name='NN.DecodeHCLowUpCollapsePrepareBatch')
class DecodeHCLowUpCollapsePrepareBatch(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    norm = input_parameter(is_tensor())
    tickets = variadic_input_parameter(is_tensor(), memory_effect="read_write")
    encoding = attribute_parameter()
    k = attribute_parameter()
    n = attribute_parameter()
    modes = attribute_parameter()
    streams = attribute_parameter()
    emit_inject = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        batch, width = _static(xs[0].type, 'float32')
        if (attrs['streams'] not in (0, 4) or width != 256 + attrs['streams'] or attrs['k'] != 256
                or attrs['n'] != 8192 or attrs['encoding'] not in ('Q5_K', 'Q6_K')
                or type(attrs['emit_inject']) is not bool or attrs['emit_inject'] and not attrs['streams']):
            raise IRSchemaError('Invalid fused HC low/up geometry.')
        _native_weight(xs[1], attrs['encoding'], 256, 8192)
        _expect(xs[2], 'float32', (batch, 4, 2048))
        modes = tuple(attrs['modes'])
        if not modes or len(set(modes)) != len(modes) or any(
                mode not in ('none', 'round_bf16', 'q8_0_f16_scale', 'q8_k_signed_max_f32_scale') for mode in modes):
            raise IRSchemaError('Invalid fused HC collapse modes.')
        fields = tuple(tensor_type('float32', (batch, 2048)) for _ in modes)
        if attrs['emit_inject']:
            fields += (tensor_type('float32', (batch, 4)),)
        if len(xs) not in (3,4):
            raise IRSchemaError('HC up takes at most one typed GPU ticket tensor.')
        if len(xs) == 4:
            _expect(xs[3], 'int32', (256,))
            if batch != 3 or attrs['encoding'] != 'Q6_K' or not attrs['emit_inject'] or set(modes) != {'none','q8_0_f16_scale','q8_k_signed_max_f32_scale'}:
                raise IRSchemaError('Dual HC ticket variant is restricted to exact M3 Q6 geometry.')
        return fields[0] if len(fields) == 1 else TupleType(fields)


@op_definition('nn.decode_hc_moe_norm_prepare_batch', namespace='nn', functional_name='decode_hc_moe_norm_prepare_batch',
               display_name='NN.DecodeHCMoENormPrepareBatch')
class DecodeHCMoENormPrepareBatch(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    routed = input_parameter(is_tensor())
    probability = input_parameter(is_tensor())
    shared = input_parameter(is_tensor())
    shared_gate = input_parameter(is_tensor())
    inject = input_parameter(is_tensor())
    epsilon = attribute_parameter()
    mode = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, streams, hidden = _static(xs[0].type, 'float32')
        _expect(xs[2], 'float32', (rows, 8, hidden))
        DecodeMoECombineBatch.infer_type(xs[2:6], {})
        _expect(xs[6], 'float32', (rows, streams))
        if (streams, hidden) != (4, 2048):
            raise IRSchemaError('Owned MoE normalization needs four HC streams.')
        norm, prepared = DecodeHCNormPrepareBatch.infer_type(xs[:2], attrs).fields
        return TupleType((norm, prepared, xs[0].type))


@op_definition('nn.decode_hc_add_norm_prepare_batch', namespace='nn', functional_name='decode_hc_add_norm_prepare_batch',
               display_name='NN.DecodeHCAddNormPrepareBatch')
class DecodeHCAddNormPrepareBatch(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    update = input_parameter(is_tensor())
    inject = input_parameter(is_tensor())
    epsilon = attribute_parameter()
    mode = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        residual = DecodeHCAddBatch.infer_type((xs[0], xs[2], xs[3]), {})
        norm, prepared = DecodeHCNormPrepareBatch.infer_type(xs[:2], attrs).fields
        return TupleType((norm, prepared, residual))


@op_definition('nn.decode_gdn_gated_rms_prepare_batch', namespace='nn', functional_name='decode_gdn_gated_rms_prepare_batch',
               display_name='NN.DecodeGDNGatedRMSPrepareBatch')
class DecodeGDNGatedRMSPrepareBatch(OpDefinition):
    x = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    qkvz = input_parameter(is_tensor())
    heads = attribute_parameter()
    epsilon = attribute_parameter()
    gate_offset = attribute_parameter()
    mode = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        result = DecodeGDNGatedRMSBatch.infer_type(xs, attrs)
        _, columns = _static(result, 'float32')
        if (columns // attrs['heads']) % _prepare_group(attrs['mode']):
            raise IRSchemaError('Fused GDN prepare cannot span a head boundary.')
        return result


@op_definition('nn.decode_swiglu_prepare_batch', namespace='nn', functional_name='decode_swiglu_prepare_batch',
               display_name='NN.DecodeSwiGLUPrepareBatch')
class DecodeSwiGLUPrepareBatch(OpDefinition):
    gate = input_parameter(is_tensor())
    up = input_parameter(is_tensor())
    mode = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        shape = _static(xs[0].type, 'float32')
        _expect(xs[1], 'float32', shape)
        if len(shape) not in (2, 3) or shape[-1] % _prepare_group(attrs['mode']):
            raise IRSchemaError('Fused SwiGLU needs complete rank-two or rank-three quantization rows.')
        return tensor_type('float32', shape)


@op_definition('nn.decode_hc_low_prepare_batch', namespace='nn', functional_name='decode_hc_low_prepare_batch',
               display_name='NN.DecodeHCLowPrepareBatch')
class DecodeHCLowPrepareBatch(OpDefinition):
    x = input_parameter(is_tensor())
    rank = attribute_parameter()
    streams = attribute_parameter()
    mode = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        rows, columns = _static(xs[0].type, 'float32')
        rank, streams = _int(attrs['rank']), _int(attrs['streams'], 0)
        if columns != rank + streams or rank % _prepare_group(attrs['mode']):
            raise IRSchemaError('Fused HC low prepare requires complete quantization groups and injection columns.')
        low = tensor_type('float32', (rows, rank))
        return TupleType((low, tensor_type('float32', (rows, streams)))) if streams else low


@op_definition('nn.decode_hc_collapse_prepare_batch', namespace='nn', functional_name='decode_hc_collapse_prepare_batch',
               display_name='NN.DecodeHCCollapsePrepareBatch')
class DecodeHCCollapsePrepareBatch(OpDefinition):
    x = input_parameter(is_tensor())
    gate = input_parameter(is_tensor())
    modes = attribute_parameter()

    @classmethod
    def infer_type(cls, xs, attrs):
        result = DecodeHCCollapseBatch.infer_type(xs, attrs)
        _, hidden = _static(result, 'float32')
        modes = attrs['modes']
        if not isinstance(modes, (tuple, list)) or not 1 <= len(modes) <= 3 or len(set(modes)) != len(modes):
            raise IRSchemaError('HC collapse needs one to three distinct activation modes.')
        for mode in modes:
            if mode not in ('none', 'round_bf16') and hidden % _prepare_group(mode):
                raise IRSchemaError('Fused HC collapse prepare requires complete quantization groups.')
        return TupleType(tuple(result for _ in modes)) if len(modes) > 1 else result
