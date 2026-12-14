# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Encode ordinary native-GGML leaves from selected, bufferized formals."""
from math import log, prod

from flagmega.errors import CodegenError
from flagmega.ir.distributed_inference import all_broadcast, tensor_of
from flagmega.ir.model import DistributedType, RefType, TensorType, TupleType, VectorType


def ceil(n, d): return (n+d-1)//d


def pow2(n): return 1 << (n-1).bit_length()


def packed_row_panel_eligible(op, attrs, inputs, result, pure):
    """Two stock four-row accumulators, no split K or changed reduction tree."""
    from flagmega.ir.ops.nn.quantized.ggml_decode import ENCODINGS
    if (op != 'nn.ggml_matvec' or not pure or len(inputs) != 2 or result is None
            or attrs.get('encoding') not in ENCODINGS
            or set(attrs) - {'encoding', 'k', 'n', 'load_rounding'}
            or attrs.get('load_rounding', 'none') != 'none'):
        return False
    k,n = attrs.get('k'),attrs.get('n')
    if type(k) is not int or type(n) is not int:
        return False
    block, nbytes = ENCODINGS[attrs['encoding']]
    # No K tail, >=2 complete row panels, and bound private accumulator
    # geometry to 2*4*256 F32 values over 4 waves (8 lanes' values/thread).
    if not 0 < k < 2**31 or k % 256 or k % block or not 8 <= n <= 2**31-8:
        return False
    row_bytes = k//block*nbytes
    if row_bytes >= 2**31 or n*row_bytes >= 2**63:
        return False
    values = [*inputs,result]
    for value, expected, dtype in zip(values, ((k,),(n,k//block*nbytes),(n,)), ('float32','uint8','float32')):
        if isinstance(value,DistributedType) and not all_broadcast(value): return False
        ty=tensor_of(value)
        if (not isinstance(ty,TensorType) or ty.dtype.value!=dtype
                or any(not d.is_fixed for d in ty.shape) or tuple(d.fixed_value for d in ty.shape)!=expected
                or ty.layout.strides or ty.layout.order or ty.layout.vector_lanes or ty.layout.tag!='dense'):
            return False
    return True


def leaf_parameters(op, attrs, inputs, result, *, row_panels=1, c550_paired_gdn_heads=False):
    """Compute independent CTA bounds from verified SSA shapes, not a model."""
    def canonical(value):
        if isinstance(value, RefType):
            return all(canonical(field) for _,field in value.fields)
        if isinstance(value, TupleType):
            return all(canonical(field) for field in value.fields)
        if isinstance(value, DistributedType) and not all_broadcast(value):
            return False
        ty = tensor_of(value)
        return (isinstance(ty,TensorType) and not isinstance(ty.dtype,VectorType)
                and not ty.layout.strides and not ty.layout.order and not ty.layout.vector_lanes
                and ty.layout.tag=='dense')
    if not all(canonical(v) for v in (*inputs, *((result,) if result is not None else ()))):
        raise CodegenError(f'Native GGML candidate {op!r} needs canonical whole operands and state')
    def shape(value):
        ty = tensor_of(value)
        return tuple(d.fixed_value for d in ty.shape)
    x = shape(inputs[0]) if op not in ('nn.decode_history_position', 'nn.decode_control_read', 'nn.decode_speculative_seed') else ()
    a = dict(attrs)
    f = op.split('.')[-1]
    f = 'ggml_routed_matvec_batch' if f == 'ggml_grouped_matvec_batch' else f
    args = {'tile': 256}
    if f in ('ggml_matvec','ggml_routed_matvec','ggml_matvec_batch','ggml_routed_matvec_batch'):
        args.update(a, routes=a.get('routes',1), experts=a.get('experts',1), distinct_inputs=a.get('distinct_inputs',False))
        if f.endswith('_batch'):
            args['batch'] = x[0]
        if args['k'] < 1 or args['n'] < 1: raise CodegenError('Invalid native matvec grid')
        if type(row_panels) is not int or row_panels not in (1,2) or row_panels==2 and f!='ggml_matvec':
            raise CodegenError('Unsupported ordinary row panel resource contract')
        if row_panels>1: args['row_panels']=row_panels
        grid = ceil(a['n'],4*row_panels)*args['routes']*args.get('batch', 1)
    elif f == 'decode_hc_down_low_prepare_batch':
        args.update(a, rows=x[0], batch=x[0], group=32 if a['mode'] == 'q8_0_f16_scale' else 256)
        grid = x[0]
    elif f in ('decode_hc_up_collapse_prepare_batch', 'decode_hc_low_up_collapse_prepare_batch'):
        tile = 256 if 'q8_k_signed_max_f32_scale' in a['modes'] and len(inputs) != 4 else 32
        args.update(a, rows=x[0], batch=x[0], hidden=2048, tile=tile, tiles=2048 // tile)
        grid = x[0] * args['tiles']
    elif f == 'ggml_prepare_activation':
        group = {'q8_0_f16_scale':32,'q8_k_signed_max_f32_scale':256,'round_bf16':256}[a['mode']]
        if x[-1]%group: raise CodegenError('Ordinary activation tile must be complete')
        args.update(a,group=group,length=prod(x))
        grid = prod(x)//group
    elif f == 'ggml_gather_rows':
        args.update(a,block=pow2(a['k'])); grid=x[0]
    elif f in ('decode_grouped_rms','decode_ple_gate','decode_gdn_normalize','decode_position_rope'):
        args.update(a,rows=x[0],width=x[1],block=pow2(x[1]),per_group=f=='decode_grouped_rms' and len(shape(inputs[1]))==2)
        grid=x[0]
    elif f in ('decode_history_position','decode_history_advance','decode_history_advance_ring',
               'decode_ngram_hash','decode_ngram_hash_ring','decode_control_read','decode_router','decode_pool_selection',
               'decode_pooled_index_write'):
        args.update(a); grid=1
        if f=='decode_router': args.update(width=x[0],block=pow2(x[0]),routes_block=pow2(a['routes']))
        if f=='decode_pool_selection': args.update(width=x[0],block=pow2(x[0]))
        if f in ('decode_ngram_hash','decode_ngram_hash_ring'):
            args.update(heads=len(a['head_sizes']),block=pow2(len(a['head_sizes'])))
        if f=='decode_pooled_index_write': args.update(width=x[0],capacity=shape(inputs[3])[0]*a['page_size'],block=pow2(x[0]))
    elif f == 'decode_gdn_normalize_batch':
        args.update(a, columns=x[1], block=pow2(a['width']))
        grid = x[0] * a['heads']
    elif f == 'decode_qsa_qkv_rope_kv_batch':
        rows, index_width = x
        width = shape(inputs[7])[0]
        index_heads = shape(inputs[1])[1] // index_width
        heads = shape(inputs[2])[1] // (2 * width)
        kv_heads = shape(inputs[3])[1] // width
        tasks = index_heads + heads + kv_heads
        args.update(a, rows=rows, index_width=index_width, index_heads=index_heads, heads=heads,
                    kv_heads=kv_heads, width=width, block=pow2(width), index_block=pow2(index_width),
                    tasks=tasks, capacity=shape(inputs[10])[0] * a['page_size'])
        grid = 1 + rows * tasks
    elif f == 'decode_shift_conv_norm_ring_batch':
        args.update(a, rows=x[0], columns=x[1], block=pow2(a['head_width']))
        grid = a['width'] // a['head_width']
        if (c550_paired_gdn_heads and x[0] == 3 and a['slots'] == 4 and a['taps'] == 4
                and a['head_width'] == 128 and a['width'] == 8192
                and a['layers'] * a['width'] * 12 <= 2**31):
            args['head_rows'] = True
            grid *= x[0]
    elif f == 'decode_qsa_all_visible_pools':
        args.update(a, block=pow2(a['pools']))
        grid = x[0]
    elif f == 'decode_qsa_cache_write_batch':
        rows, index_width = x
        width = shape(inputs[4])[0]
        heads = shape(inputs[1])[1] // width
        args.update(a, rows=rows, index_width=index_width, width=width, kv_heads=heads,
                    block=pow2(width), index_block=pow2(index_width),
                    capacity=shape(inputs[6])[0] * a['page_size'])
        grid = 1 + rows * heads
    elif f == 'decode_qsa_pool_score_batch':
        blocks = shape(inputs[2])[0] * a['page_size'] // a['pool_size']
        args.update(a, heads=x[1] // a['width'], blocks=blocks, block=pow2(a['width']))
        grid = x[0] * blocks
    elif f == 'decode_qsa_pool_select_batch':
        args.update(a, width=x[1], block=pow2(x[1]))
        grid = x[0]
    elif f == 'decode_qsa_sparse_attend_gate_batch':
        capacity = shape(inputs[4])[0] * a['page_size']
        args.update(a, heads=x[1] // a['width'], block=pow2(a['width']), capacity=capacity,
                    pools=capacity // a['pool_size'], ordered_pool_walk=True)
        grid = x[0] * args['heads']
    elif f == 'decode_swiglu_prepare_batch':
        group = {'q8_0_f16_scale': 32, 'q8_k_signed_max_f32_scale': 256}[a['mode']]
        args.update(a, group=group, width=x[-1], rows=prod(x[:-1]))
        grid = prod(x) // group
    elif f in ('decode_hc_norm_batch', 'decode_hc_norm_prepare_batch', 'decode_hc_add_norm_prepare_batch', 'decode_hc_moe_norm_prepare_batch'):
        rows, streams, hidden = x
        args.update(a, rows=rows, streams=streams, hidden=hidden, block=pow2(hidden))
        grid = rows * streams
    elif f in ('decode_hc_low_inject_batch', 'decode_hc_low_prepare_batch'):
        args.update(a, block=pow2(a['rank']), stream_block=pow2(a['streams']))
        grid = x[0]
    elif f in ('decode_hc_collapse_batch', 'decode_hc_collapse_prepare_batch', 'decode_hc_add_batch', 'decode_moe_combine_batch'):
        rows, streams, hidden = x
        tiles = ceil(hidden, 256)
        args.update(a, streams=streams, routes=streams, hidden=hidden, tiles=tiles)
        grid = rows * tiles * (streams if f == 'decode_hc_add_batch' else 1)
    elif f == 'decode_router_gemv_topk_batch':
        args.update(a, rows=x[0], width=256)
        grid = 1 if a['emit_expert_table'] else x[0]
    elif f == 'decode_router_batch':
        if a.get('fast_topk') is not True:
            a.pop('fast_topk', None)
        rows, width = x
        args.update(a, rows=rows, width=width, block=pow2(width), routes_block=pow2(a['routes']))
        grid = 1 if a.get('emit_expert_table') else rows
    elif f == 'decode_shift_conv_ring_batch':
        args.update(a, rows=x[0], columns=x[1])
        grid = ceil(a['width'], 256)
    elif f == 'decode_delta_recurrence_ring_batch':
        tiles = ceil(a['width'], 4)
        args.update(a, rows=x[0], tiles=tiles, block=pow2(a['width']))
        grid = a['heads_v'] * tiles
        if (c550_paired_gdn_heads and x[0] == 3 and a['slots'] == 4 and a['width'] == 128
                and a['heads_v'] == 32):
            args['head_half_rows'] = True
            grid //= 4
    elif f in ('decode_gdn_gated_rms_batch', 'decode_gdn_gated_rms_prepare_batch'):
        rows, columns = x
        width = columns // a['heads']
        args.update(a, rows=rows, width=width, columns=shape(inputs[2])[1], block=pow2(width))
        grid = rows * a['heads']
    elif f == 'decode_speculative_commit':
        args.update(a, drafts=x[0]); grid = 1
    elif f == 'decode_speculative_seed':
        width = shape(inputs[0].fields[1][1])[0]
        args['width'] = width; grid = ceil(width, 256)
    elif f == 'decode_speculative_feedback':
        width = shape(inputs[2])[1]
        args.update(a, rows=x[0], rows_block=pow2(x[0]), width=width); grid = ceil(width, 256)
    elif f in ('decode_shift_conv', 'decode_shift_conv_ring'):
        args.update(a); grid = ceil(a['width'],256)
    elif f in ('decode_dilated_conv', 'decode_dilated_conv_ring'):
        args.update(a,width=x[0],taps=shape(inputs[1])[1]);grid=ceil(x[0],256)
    elif f in ('decode_delta_recurrence', 'decode_delta_recurrence_ring'):
        args.update(a,block=pow2(a['width']));grid=a['heads_v']*ceil(a['width'],4)
    elif f=='decode_pooled_index_score':
        p=shape(inputs[2])[0]*a['page_size']//a['pool_size']; args.update(a,heads=x[0],width=x[1],blocks=p,block=pow2(x[1]));grid=p
    elif f=='decode_paged_kv_write':
        args.update(a,heads=x[0],width=x[1],capacity=shape(inputs[3])[0]*a['page_size']);grid=ceil(prod(x),256)
    elif f=='decode_sparse_paged_attention':
        p = shape(inputs[3])[0]*a['page_size'];args.update(a,heads=x[0],width=x[1],capacity=p,block=pow2(x[1]));grid=x[0]
    elif f=='decode_route_weighted_sum':args.update(routes=x[0],width=x[1]);grid=ceil(x[1],256)
    else: raise CodegenError(f'No ordinary implementation for typed decode op {op!r}')
    if f == 'decode_hc_add_norm_prepare_batch':
        args['fused_residual_add'] = True
    if f in ('decode_hc_norm_prepare_batch', 'decode_hc_add_norm_prepare_batch', 'decode_hc_moe_norm_prepare_batch', 'decode_gdn_gated_rms_prepare_batch', 'decode_hc_low_prepare_batch'):
        args['group'] = {'q8_0_f16_scale': 32, 'q8_k_signed_max_f32_scale': 256}[a['mode']]
    if 'theta' in a:
        args['theta_coefficient'] = -log(a['theta']) / (a['rotary']//2)
    if not isinstance(grid,int) or not 0<grid<2**31:
        raise CodegenError('Native leaf grid exceeds signed i32 extent')
    if args.get('block',1)>16384 or f=='decode_sparse_paged_attention' and args['capacity']>8192:
        raise CodegenError(f'Native leaf block/state extent exceeds reviewed ordinary bound: {f}')
    return args,(grid,1,1)


def project_standalone_warps(descriptor, *, specialized_geometry=False):
    """Retune only isolated entrypoints, before independent clustering."""
    two_wave = set()
    retile = {}
    for program in descriptor.get('programs', ()):
        calls = program['render_calls']
        if (len(calls) != 1 or len(program['entry_events']) != 1 or any(program.get(key) for key in (
                'device_functions', 'pipeline_schedule', 'distributed_entry', 'scoped_entry_arguments'))):
            continue
        call, = calls
        a = call.get('leaf', {})
        if (call['family'] == 'ggml_matvec_batch' and (a.get('encoding'), a.get('k'), a.get('batch')) == ('BF16', 2048, 3)
                and a.get('n') in (8192,2048) and program.get('owning_function') == 'main'):
            a['hc_bf16_slab'] = 512
            retile[program['symbol']] = a['n'] // 8
        if (call['family'] == 'ggml_matvec_batch' and (a.get('encoding'),a.get('k'),a.get('n'),a.get('batch')) == ('BF16',2048,128,3)
                and program.get('owning_function','').startswith('verify_qsa_batch')):
            a['bf16_row_tile'] = 8
            a['qsa_bf8'] = True
            retile[program['symbol']] = 48
        if a.get('hc_norm_split_prepare'):
            retile[program['symbol']] = 48 if specialized_geometry else 24
            if specialized_geometry:
                call['metax_decode_leaf_geometry_hc_norm'] = True
        if specialized_geometry:
            family = call['family']
            # Keep the fused HC MoE normalization: production basic-pipeline
            # compilation of the split-pair prototype uses 83 registers.
            if family == 'decode_swiglu_prepare_batch' and a.get('width') == 512:
                if a.get('compact_q8_elements') == 512 and a.get('compact_q8_cuda_round'):
                    a['q8_tile128'] = True
                    retile[program['symbol']] = a['rows'] * 4
            if family == 'decode_qsa_qkv_rope_kv_batch' and a.get('rotary') == 64:
                a['qsa_rope_byteperm'] = True
            if family == 'decode_qsa_sparse_attend_gate_batch' and a.get('qsa_fp16_cache'):
                a['qsa_ordered_v4'] = True
            if (family == 'ggml_matvec_batch' and a.get('encoding') == 'Q8_0' and a.get('compact_q8_integer')
                    and (a.get('k'), a.get('n'), a.get('batch')) == (8192, 260, 3)):
                call['metax_decode_leaf_geometry_hc_down'] = True
        if (call['family'] == 'ggml_matvec_batch'
                and (a.get('encoding'), a.get('k'), a.get('n'), a.get('batch')) == ('F32', 2048, 256, 3)
                and a.get('routes') == 1 and a.get('load_rounding', 'none') == 'none'
                and not call.get('second_routed')):
            call['metax_router_fp32_projection'] = True
            retile[program['symbol']] = 256
        if (call['family'] == 'decode_shift_conv_norm_ring_batch' and a.get('head_rows')
                or call['family'] == 'decode_gdn_gated_rms_prepare_batch'
                and (a.get('rows'), a.get('width'), a.get('heads'), a.get('group')) == (3, 128, 32, 32)
                and a.get('compact_q8_elements') == 4096 and a.get('compact_q8_cuda_round')):
            program['num_warps'] = 2
            two_wave.add(program['symbol'])
    for launch in descriptor.get('kernels', ()):
        if launch['entry_symbol'] in two_wave:
            launch['num_warps'] = 2
        if launch['entry_symbol'] in retile:
            launch['grid'] = [retile[launch['entry_symbol']], 1, 1]


def decode_leaf_call(raw):
    from flagmega.codegen.triton.renderers.common import _pointer
    from flagmega.codegen.triton.renderers.tensor.tensor_transform_renderers import _tensor_type
    def flatten(p):
        bs=p['buffers']
        if len(bs)==1:return _tensor_type(bs[0]['abi'])
        return RefType(p['formal'],tuple((str(i),_tensor_type(b['abi'])) for i,b in enumerate(bs)))
    fused_gate = raw['parameters'].get('gated_prepare', False)
    values=[flatten(p) for p in raw['inputs'] if not (fused_gate and p['formal']=='gate')]
    panels=raw['parameters'].get('row_panels',1)
    if panels!=1:
        outputs=[flatten(p) for p in raw['outputs']]
        if (len(outputs)!=1 or raw['parameters'].get('compute_num_warps')!=4
                or not packed_row_panel_eligible(raw['semantic_op'],raw['semantic_attrs'],values,outputs[0],True)):
            raise CodegenError('Packed row panels rejected by physical type/resource proof')
        # The shared runtime's tensor I/O disjointness is verified on bind for
        # opt-in artifacts. Here reject internal in-place or overlapped spans.
        def span(p):
            binding,=p['buffers']; abi=binding['abi']
            dims=tuple(abi['logical_shape'])
            want=tuple(prod(dims[i+1:]) for i in range(len(dims)))
            if tuple(abi['scalar_storage_strides'])!=want or 'view_byte_offset' in abi:
                raise CodegenError('Packed row panels require fixed canonical contiguous spans')
            begin=abi.get('pool_byte_offset',0)
            return binding['runtime_argument'],abi['physical_buffer'],begin,begin+prod(dims)*abi['scalar_itemsize']
        da,dp,ds,de=span(raw['outputs'][0])
        for p in raw['inputs']:
            sa,sp,ss,se=span(p)
            if dp==sp or (da==sa and max(ds,ss)<min(de,se)):
                raise CodegenError('Packed row panels cannot write an aliased input')
    semantic_attrs = raw['semantic_attrs']
    packed_mode = semantic_attrs.get('packed_activation', 'none')
    compact_k = raw['parameters'].get('compact_q8k_elements')
    compact_q8 = raw['parameters'].get('compact_q8_elements')
    if packed_mode == 'q8_k_signed_max_f32_scale':
        compact_k = semantic_attrs['k']
    elif packed_mode == 'q8_0_f16_scale':
        compact_q8 = semantic_attrs['k']
    compact = compact_q8 or compact_k
    is_consumer = raw['semantic_op'] in ('nn.ggml_matvec', 'nn.ggml_matvec_batch',
                                        'nn.ggml_routed_matvec', 'nn.ggml_routed_matvec_batch', 'nn.ggml_grouped_matvec_batch',
                                        'nn.decode_hc_down_low_prepare_batch', 'nn.decode_hc_up_collapse_prepare_batch')
    if compact:
        from dataclasses import replace
        from flagmega.ir.model import DType
        from flagmega.ir.dim_expr import DimConst
        if is_consumer:
            source = tensor_of(values[0])
            values[0] = replace(source, dtype=DType.FLOAT32, shape=(*source.shape[:-1], DimConst(compact)))
    paired_gdn_heads = raw['parameters'].get('c550_paired_gdn_heads') is True
    args, grid = leaf_parameters(raw['semantic_op'], raw['semantic_attrs'], values, None,
                                 row_panels=panels, c550_paired_gdn_heads=paired_gdn_heads)
    if paired_gdn_heads and not (args.get('head_rows') or args.get('head_half_rows')):
        raise CodegenError('C550 GDN paired_gdn_heads geometry changed during bufferization')
    if compact:
        arg = 'x' if is_consumer else 'result'
        abi = next(p['buffers'][0]['abi'] for p in (*raw['inputs'],*raw['outputs']) if p['formal']==arg)
        align = 16 if compact_k else 2
        packed_row = compact + compact // (8 if compact_k else 16)
        shape = tuple(abi['logical_shape'])
        strides = tuple(prod(shape[i + 1:]) for i in range(len(shape)))
        if (abi['scalar_dtype'] != 'uint8' or len(shape) not in ((1, 2, 3) if compact_k else (1, 2)) or shape[-1] != packed_row
                or tuple(abi['scalar_storage_strides']) != strides or abi.get('view_byte_offset')
                or abi.get('alignment_bytes', 1) % align or abi.get('pool_byte_offset', 0) % align):
            raise CodegenError('Compact Q8 ABI requires two-byte aligned canonical q+scale')
        args['compact_q8k_elements' if compact_k else 'compact_q8_elements'] = compact
        if raw['parameters'].get('compact_q8_cuda_round', False):
            owned_producer = raw['semantic_op'] in ('nn.decode_hc_down_low_prepare_batch', 'nn.decode_hc_up_collapse_prepare_batch') and any(
                layout == 'compact_q8_elements' for _, layout, _ in raw['parameters'].get('compact_producer_fields', ()))
            if not owned_producer and not (fused_gate and raw['semantic_op']=='nn.decode_grouped_rms') and (raw['semantic_op']!='nn.ggml_prepare_activation' or args.get('mode')!='q8_0_f16_scale'):
                raise CodegenError('CUDA-style rounding requires a compact Q8_0 producer')
            args['compact_q8_cuda_round'] = True
        if packed_mode == 'q8_0_f16_scale' or raw['parameters'].get('compact_q8_integer', False):
            if not is_consumer or args.get('encoding') != 'Q8_0' or compact % 256 or panels != 1:
                raise CodegenError('Integer Q8 needs complete compact groups and ordinary dense Q8_0')
            args['compact_q8_integer'] = True
    if raw['semantic_op'] in ('nn.decode_hc_down_low_prepare_batch', 'nn.decode_hc_up_collapse_prepare_batch'):
        args['owned_input_compact'] = bool(compact)
    producer_fields = raw['parameters'].get('compact_producer_fields', ())
    qsa_mode = semantic_attrs.get('compact_mode', 'none')
    if qsa_mode != 'none':
        qsa_kquant = qsa_mode == 'q8_k_signed_max_f32_scale'
        qsa_width = args['heads'] * args['width']
        producer_fields = ((0, 'compact_q8k_elements' if qsa_kquant else 'compact_q8_elements', qsa_width),)
        args['mode'] = qsa_mode
    if producer_fields:
        outputs = [b for p in raw['outputs'] for b in p['buffers']]
        modes = args.get('modes', ())
        for field, layout, width in producer_fields:
            abi = outputs[field]['abi']
            is_k = layout == 'compact_q8k_elements'
            align = 16 if is_k else 2
            shape = tuple(abi['logical_shape'])
            mode = modes[field] if modes else args.get('mode')
            expected_mode = 'q8_k_signed_max_f32_scale' if is_k else 'q8_0_f16_scale'
            if (layout not in ('compact_q8_elements', 'compact_q8k_elements') or mode != expected_mode
                    or abi['scalar_dtype'] != 'uint8' or shape[-1] != width + width // (8 if is_k else 16)
                    or tuple(abi['scalar_storage_strides']) != tuple(prod(shape[i+1:]) for i in range(len(shape)))
                    or abi.get('view_byte_offset') or abi.get('alignment_bytes', 1) % align
                    or abi.get('pool_byte_offset', 0) % align):
                raise CodegenError('Compact fused producer field has an incompatible physical ABI.')
            args[layout] = width
        args['compact_fields'] = tuple(field for field, _, _ in producer_fields)
        args['compact_q8_cuda_round'] = qsa_mode == 'q8_0_f16_scale' or raw['parameters'].get('compact_q8_cuda_round', False)
    for feature, op, encoding, block_bytes in (
            ('q5k_header_words', 'nn.ggml_matvec', 'Q5_K', 176),
            ('q4k_header_words', 'nn.ggml_routed_matvec', 'Q4_K', 144),
            ('iq4xs_header_words', 'nn.ggml_routed_matvec', 'IQ4_XS', 136)):
        if not raw['parameters'].get(feature, False):
            continue
        if (('nn.ggml_routed_matvec' if raw['semantic_op'] == 'nn.ggml_grouped_matvec_batch'
             else raw['semantic_op'].removesuffix('_batch')) != op or args.get('encoding') != encoding or panels != 1
                or raw['parameters'].get('compute_num_warps') != 4):
            raise CodegenError(f'{feature} requires ordinary four-wave {encoding} {op}')
        weight, = next(p['buffers'] for p in raw['inputs'] if p['formal'] == 'weight')
        abi = weight['abi']
        row = args['k'] // 256 * block_bytes
        shape, strides = (args['n'], row), (row, 1)
        if op == 'nn.ggml_routed_matvec':
            shape, strides = (args['experts'], *shape), (args['n'] * row, *strides)
        # Row and expert strides are multiples of four, even with a dynamic
        # expert id. Caller proofs and runtime base checks cover the view.
        if (args['k'] % 256 == 0 and abi.get('scalar_dtype') == 'uint8'
                and tuple(abi['logical_shape']) == shape
                and tuple(abi['scalar_storage_strides']) == strides
                and int(abi.get('alignment_bytes', 1)) % 4 == 0
                and int(abi.get('pool_byte_offset', 0)) % 4 == 0
                and not abi.get('component_stride_scalar_elements', 0)
                and 'view_byte_offset' not in abi):
            args[feature] = True
    if raw['parameters'].get('q5_nibble_pairs', False) and args.get('q5k_header_words') and args.get('rows_per_cta', 4) == 4:
        args['q5_nibble_pairs'] = True
    if (raw['parameters'].get('iq4_byteperm', False) and args.get('iq4xs_header_words', False)
            and int(abi.get('alignment_bytes', 1)) >= 4):
        args['iq4_byteperm'] = True
    if raw['parameters'].get('q4_nibble_pairs', False) and args.get('q4k_header_words') and args.get('rows_per_cta', 4) == 4:
        abi, = (x['buffers'][0]['abi'] for x in raw['inputs'] if x['formal'] == 'weight')
        if int(abi.get('alignment_bytes', 1)) >= 4:
            args['q4_nibble_pairs'] = True
    for q6_option in ('q6_tail_scale', 'q6_halfwords'):
        if not raw['parameters'].get(q6_option, False):
            continue
        if (raw['semantic_op'].removesuffix('_batch') != 'nn.ggml_matvec' or args.get('encoding') != 'Q6_K' or panels != 1
                or raw['parameters'].get('compute_num_warps') != 4):
            raise CodegenError('Q6_K tail scales require ordinary four-wave dense packed matvec')
        weight, = next(p['buffers'] for p in raw['inputs'] if p['formal'] == 'weight')
        abi = weight['abi']
        row = args['k'] // 256 * 210
        if (args['k'] % 256 == 0 and abi.get('scalar_dtype') == 'uint8'
                and tuple(abi['logical_shape']) == (args['n'], row)
                and tuple(abi['scalar_storage_strides']) == (row, 1)
                and int(abi.get('alignment_bytes', 1)) % 2 == 0
                and int(abi.get('pool_byte_offset', 0)) % 2 == 0
                and not abi.get('component_stride_scalar_elements', 0)
                and 'view_byte_offset' not in abi):
            args[q6_option] = True
    if raw['parameters'].get('q8_scale_blocks', False):
        if (raw['semantic_op'].removesuffix('_batch') != 'nn.ggml_matvec' or args.get('encoding') != 'Q8_0' or panels != 1
                or raw['parameters'].get('compute_num_warps') != 4):
            raise CodegenError('Q8_0 block scales require ordinary four-wave dense packed matvec')
        weight, = next(p['buffers'] for p in raw['inputs'] if p['formal'] == 'weight')
        abi = weight['abi']
        row = args['k'] // 32 * 34
        if (args['k'] % 256 == 0 and abi.get('scalar_dtype') == 'uint8'
                and tuple(abi['logical_shape']) == (args['n'], row)
                and tuple(abi['scalar_storage_strides']) == (row, 1)
                and int(abi.get('alignment_bytes', 1)) % 2 == 0
                and int(abi.get('pool_byte_offset', 0)) % 2 == 0
                and not abi.get('component_stride_scalar_elements', 0)
                and 'view_byte_offset' not in abi):
            args['q8_scale_blocks'] = True
    if raw['parameters'].get('q8_two_rows', False):
        if (not args.get('q8_scale_blocks') or not 52 <= grid[0] // args.get('batch', 1) < 104
                or (args['n'] + 1) // 2 < 104):
            raise CodegenError('Q8_0 two rows rejected by packed alignment or grid supply proof')
        args['rows_per_cta'] = 2
        grid = (((args['n'] + 1) // 2) * args.get('batch', 1), 1, 1)
    if raw['parameters'].get('gated_prepare', False):
        args['gated_prepare'] = True
    if raw['parameters'].get('prepare_group4', False):
        if raw['semantic_op'] != 'nn.ggml_prepare_activation' or args.get('mode') != 'q8_0_f16_scale' or grid[0] % 4:
            raise CodegenError('Prepare group-4 requires complete contiguous 32-element groups')
        args['prepare_group4'] = True
        grid = (grid[0] // 4, 1, 1)
    if raw['semantic_op'] == 'nn.decode_qsa_sparse_attend_gate_batch':
        state = next((p['buffers'] for p in raw['inputs'] if p['formal'] == 'kv_state'), ())
        args['qsa_fp16_cache'] = len(state) == 2 and all(
            b['abi']['scalar_dtype'] == 'float16' and b['abi'].get('alignment_bytes', 1) % 16 == 0
            and b['abi'].get('pool_byte_offset', 0) % 16 == 0 and not b['abi'].get('view_byte_offset') for b in state)
    if raw['parameters'].get('hc_norm_split_prepare'):
        if (raw['semantic_op'] != 'nn.decode_hc_add_norm_prepare_batch' or grid != (12, 1, 1)
                or args['hidden'] != 2048 or args['streams'] != 4 or args['group'] != 32
                or args.get('compact_q8_elements') != 8192 or not args.get('compact_q8_cuda_round')):
            raise CodegenError('Split HC norm requires matching compact Q8_0 residual geometry')
        args['hc_norm_split_prepare'] = True
    if tuple(raw['parameters'].get('decode_leaf_grid',()))!=grid:
        raise CodegenError('Typed ordinary native leaf grid did not survive bufferization')
    out={}
    for p in (*raw['inputs'],*raw['outputs']):
        name=p['formal']; bs=p['buffers']
        for i,b in enumerate(bs):
            abi=b['abi']
            # A native GGML byte row, including its state/pointers, is bound as
            # one canonical dense allocation. Never reinterpret a sharded K/E
            # or partially assembled multiowner view as a complete row.
            if fused_gate and name == 'gate':
                shape = tuple(abi['logical_shape'])
                lanes = int(abi['scalar_lane_count'])
                if (len(shape) != 1 or tuple(abi['scalar_storage_strides']) != (lanes,)
                        or shape[0] * lanes != args['rows'] * args['width']
                        or abi['scalar_dtype'] != 'float32' or abi.get('pool_scope_stride_bytes')):
                    raise CodegenError('Fused gate requires aligned canonical contiguous FP32 vector')
                out[name] = _pointer(b)
                continue
            if (tuple(abi.get('local_capacity_shape',())) != tuple(abi.get('logical_shape',abi.get('local_capacity_shape',())))
                    or int(abi.get('scalar_lane_count',1))!=1 or int(abi.get('pool_scope_stride_bytes',0))):
                raise CodegenError(f'Native GGML leaf rejected noncanonical buffer: {name}/{i}')
            scalar=b.get('runtime_value_kind')
            from flagmega.codegen.triton.layout.physical_access import emit_scalar_immediate
            out[name if len(bs)==1 else f'{name}_{i}']=(emit_scalar_immediate(abi, b['runtime_argument'])
                if scalar=='immediate' else str(b['runtime_argument']) if scalar=='scalar' else _pointer(b))
            if scalar in ('immediate','scalar'):out[f'{name}_scalar']=True
    if raw['semantic_op'] == 'nn.decode_hc_add_norm_prepare_batch':
        out['residual_result'] = out['result_2']
    if raw['semantic_op'] in ('nn.decode_hc_down_low_prepare_batch', 'nn.decode_hc_up_collapse_prepare_batch',
                             'nn.decode_hc_low_up_collapse_prepare_batch'):
        return {'leaf': args, 'operands': out, 'decode_leaf_grid': list(grid), 'supports_metax_soa': True}
    weight_contract = None
    if raw['semantic_op'] in ('nn.ggml_routed_matvec', 'nn.ggml_routed_matvec_batch', 'nn.ggml_grouped_matvec_batch'):
        from flagmega.ir.ops.nn.quantized.ggml_decode import ENCODINGS
        be,bb = ENCODINGS.get(args['encoding'],(1,{'F16':2,'BF16':2,'F32':4}.get(args['encoding'],0)))
        row = args['k']//be*bb
        wabi = next(p['buffers'][0]['abi'] for p in raw['inputs'] if p['formal']=='weight')
        packed = args['encoding'] in ENCODINGS
        stored = (args['experts'],args['n'],row if packed else args['k'])
        expected_strides = (stored[1]*stored[2],stored[2],1)
        if (tuple(wabi['logical_shape']) != stored or tuple(wabi['scalar_storage_strides']) != expected_strides):
            raise CodegenError('Routed weight must be loaded as original rank-three dense GGML storage')
        weight_contract = {'logical_ggml_kne':[args['k'],args['n'],args['experts']], 'storage_shape':list(stored),
                           'byte_strides':[args['n']*row,row,1 if packed else bb], 'encoding':args['encoding'],
                           'block_elems':be, 'block_bytes':bb}
    source_mode = raw['parameters'].get('metax_prepared_q8')
    soa_support = (
        raw['semantic_op'] in ('nn.ggml_matvec', 'nn.ggml_routed_matvec', 'nn.ggml_matvec_batch')
        and args['encoding'] in ('Q6_K', 'Q5_K', 'Q4_K', 'IQ4_XS', 'Q8_0')
        and 256 <= args['k'] <= 8192 and args['k'] % 256 == 0
        and args['k'] & (args['k'] - 1) == 0
        and args.get('load_rounding', 'none') == 'none'
        and raw['parameters'].get('compute_num_warps') == 4
        and (source_mode in ('q8_k_signed_max_f32_scale', 'q8_0_f16_scale') or compact)
    )
    # Integer dot changes rounding before the trunk's repeated activation
    # quantizers. The terminal Q6_K projection has no downstream quantizer.
    soa_support = soa_support and (args['encoding'], args['k'], args['n']) == ('Q6_K', 2048, 248320)
    if soa_support:
        args['metax_soa_rows'] = 16 if args['n'] >= 4096 else 4
    return {'leaf': args, 'operands': out, 'decode_leaf_grid': list(grid),
             **({'metax_mma_expert_table': out['expert_table']} if 'expert_table' in out else {}),
            **({'metax_prepared_q8': source_mode} if source_mode else {}),
            **({'supports_metax_soa': True} if soa_support else {}),
            **({'ggml_weight_contract': weight_contract} if weight_contract else {})}


def project_q6_lm_head(module, descriptor):
    """Retile proved SoA leaves and fuse the native GGUF vocabulary projection."""
    programs = descriptor.get('programs', ())
    launches = descriptor.get('kernels', ())
    by_symbol = {program['symbol']: program for program in programs}
    soa_symbols = {}
    compact_kquant = any(call.get('leaf', {}).get('compact_q8k_elements')
                         for program in programs for call in program['render_calls'])
    for program in programs:
        readers = [call for call in program['render_calls'] if call.get('metax_soa_weights')]
        if not readers:
            continue
        ordered_pair = program.get('metax_batch_pair_ordered') is True
        arity = 2 if ordered_pair else 1
        if (len(readers) != arity or len(program['render_calls']) != arity
                or len(program['entry_events']) != arity or any(
                    event.get('participation_active') != 'True' or event.get('barrier_before')
                    for event in program['entry_events'])):
            raise CodegenError('C550 SoA decode needs an isolated leaf or a proved independent pair.')
        reader = readers[0]
        if ordered_pair and (readers[1]['family'] != reader['family']
                             or readers[1]['leaf'] != reader['leaf']
                             or readers[1]['metax_soa_weights'] != reader['metax_soa_weights']):
            raise CodegenError('Ordered SoA pair must use identical CTA and weight geometry.')
        leaf = reader['leaf']
        routed = reader['family'] in ('ggml_routed_matvec', 'ggml_routed_matvec_batch')
        width, rows = leaf['k'], leaf['n']
        if reader['family'] in ('decode_hc_down_low_prepare_batch', 'decode_hc_up_collapse_prepare_batch',
                                'decode_hc_low_up_collapse_prepare_batch'):
            if (reader['family'] == 'decode_hc_low_up_collapse_prepare_batch' and leaf['encoding'] == 'Q6_K'
                    and leaf['rows'] == 3 and leaf['tile'] == 32 and leaf['streams'] == 4 and leaf['emit_inject']
                    and set(leaf['modes']) in ({'none','q8_0_f16_scale'},{'none','q8_0_f16_scale','q8_k_signed_max_f32_scale'})
                    and leaf.get('compact_fields', ()) and leaf.get('compact_q8_cuda_round')):
                reader['metax_hc_up_panel16'] = True
            if (reader['family'] == 'decode_hc_low_up_collapse_prepare_batch'
                    and program.get('owning_function', '').startswith('verify_qsa_batch')
                    and (leaf['encoding'], width, rows, leaf['rows'], leaf['tile'], leaf['streams'])
                    in (('Q6_K', 256, 8192, 1, 32, 4), ('Q6_K', 256, 8192, 3, 32, 4))
                    and leaf['emit_inject'] and tuple(leaf['modes']) == ('round_bf16', 'q8_0_f16_scale')
                    and tuple(leaf.get('compact_fields', ())) == (1,) and leaf.get('compact_q8_cuda_round')
                    and 'tickets' not in reader['operands']):
                reader['metax_qsa_hc_panel16_up'] = True
            if (program.get('owning_function') == 'main' and reader['call'] in ('n25','n47','n96','n118','n822')
                    and reader['family'] == 'decode_hc_low_up_collapse_prepare_batch'
                    and (leaf['encoding'],width,rows,leaf['tile'],leaf['streams']) == ('Q5_K',256,8192,32,4)
                    and leaf['rows'] in (1,2) and set(leaf['modes']) in ({'none'}, {'none','round_bf16'})):
                reader['metax_hc_q5_panel16_up'] = True
            if (module.metadata.get('metax_nextn_hc_up_dual') is True and module.metadata.get('speculative_decode_phase') == 'round' and program.get('owning_function') == 'main'
                    and reader['family'] == 'decode_hc_low_up_collapse_prepare_batch' and leaf['encoding'] == 'Q5_K'
                    and leaf['rows'] == 1 and leaf['tile'] == 32 and set(leaf['modes']) <= {'none','round_bf16'}
                    and reader['metax_soa_weights']['weight']['planes']['ql']['offset'] == 0):
                reader['metax_hc_up_dual'] = True
                soa_symbols[program['symbol']] = 256
            else:
                soa_symbols[program['symbol']] = leaf['rows'] * leaf.get('tiles', 1)
            continue
        if reader.get('metax_q5_mtile'):
            panels, batch = reader['metax_mma_panels'], leaf['batch']
            if routed or batch not in (4, 8, 12, 16) or panels not in (1, 2, 4):
                raise CodegenError('Invalid four-column Q5_K tile plan.')
            soa_symbols[program['symbol']] = ceil(rows, 16 * panels) * (batch // 4)
            continue
        if reader.get('metax_wide_q5_xpose'):
            if (module.metadata.get('metax_nextn_hc_down_dual') is True and module.metadata.get('speculative_decode_phase') == 'round'
                    and program.get('owning_function') == 'main' and not routed
                    and (leaf['encoding'], rows, width, leaf.get('batch')) in (('Q5_K',260,8192,1),('Q5_K',256,8192,1))):
                reader['metax_hc_down_q5_dual'] = True
                soa_symbols[program['symbol']] = rows
            else:
                soa_symbols[program['symbol']] = ceil(rows, 16) * leaf.get('batch', 1)
            continue
        if reader.get('metax_q8_xpose_pair'):
            if routed or not reader.get('second_routed') or reader.get('second_soa_weights') != reader['metax_soa_weights']:
                raise CodegenError('Q8 transpose pair requires two compatible dense SoA readers.')
            soa_symbols[program['symbol']] = 2 * ceil(rows, 16)
            continue
        if (reader.get('metax_dense_xpose') and (leaf['encoding'], rows, width, leaf.get('batch')) == ('Q5_K',12288,2048,3)
                and reader.get('metax_xpose_split') == 4):
            reader['metax_dense_q5_split2'] = True
            soa_symbols[program['symbol']] = 384
            continue
        if reader.get('metax_dense_xpose'):
            soa_symbols[program['symbol']] = ceil(rows, 64 // reader['metax_xpose_split'])
            continue
        if reader.get('metax_q8_virtual_pair'):
            if routed or not reader.get('second_routed') or reader.get('second_soa_weights') != reader['metax_soa_weights']:
                raise CodegenError('Virtual Q8 pair needs two compatible dense SoA readers.')
            soa_symbols[program['symbol']] = 2 * ceil(rows, 4)
            continue
        if reader.get('metax_soa_mma'):
            second, second_layout = reader.get('second_routed'), reader.get('second_soa_weights')
            if bool(second) != bool(second_layout) or (second_layout and second_layout != reader['metax_soa_weights']):
                raise CodegenError('Paired C550 SoA MMA requires compatible typed weight readers.')
            panels = reader.get('metax_mma_panels', 1)
            batch = leaf.get('batch', 1)
            if panels not in (1, 2, 4) or batch not in (1, 2, 3, 4):
                raise CodegenError('Invalid C550 MMA panel or batch geometry.')
            if (routed and reader.get('metax_grouped_xpose') and reader.get('second_routed')
                    and (leaf['encoding'], rows, width, batch, panels) == ('IQ4_XS',512,2048,3,1)):
                reader['metax_grouped_moe_iq4_thin'] = True
                soa_symbols[program['symbol']] = 384
                continue
            soa_symbols[program['symbol']] = ceil(rows, 16 * panels) * (leaf['routes'] * batch if routed else 1)
            continue
        if reader.get('metax_soa_q8_fast'):
            direct = rows <= 512 and width >= 4096 and width % 4096 == 0
            chunk = min(4096 if direct else 1024, width & -width)
            step = 4096 // chunk
            row_tile = step if direct or rows < 2048 or (rows, width) == (2048, 4096) else max(step, 16 if rows >= 4096 or width < 1024 else 8)
            leaf['wide_step_rows'], leaf['wide_row_tile'], leaf['wide_chunk'] = step, row_tile, chunk
        elif reader.get('metax_soa_q8_order'):
            row_tile = leaf.get('rows_per_cta', 4)
        elif reader.get('metax_soa_integer') and (width + width // 8) * leaf.get('batch', 1) <= 49152:
            blocks = min(8, (width & -width) // 256)
            step = 32 // blocks
            if routed:
                row_tile = max(step, 8 if rows == 512 else 32 if rows == 2048 and width == 512 else step)
                if (module.metadata.get('metax_narrow_routed_q5_down') is True
                        and (leaf['encoding'], rows, width, leaf.get('batch', 1)) == ('Q5_K', 2048, 512, 1)
                        and leaf.get('distinct_inputs') and leaf.get('compact_q8k_elements')):
                    # One native row panel per CTA. K blocks, lane reduction
                    # order, expert routing and activation layout are unchanged.
                    row_tile = step
            elif rows >= 8192:
                row_tile = max(step, 16 if width >= 2048 else 32)
            elif rows >= 2048:
                row_tile = max(step, 8 if width >= 1024 else 16)
            else:
                row_tile = step
            leaf['wide_step_rows'], leaf['wide_row_tile'], leaf['wide_chunk'] = step, row_tile, blocks
        elif reader.get('metax_soa_fp32'):
            row_tile = 8 if reader.get('metax_soa_pair') and width == 256 else 4
        else:
            row_tile = leaf['metax_soa_rows']
        if ordered_pair:
            readers[1]['leaf'].update(leaf)
        routes = leaf['routes']
        if reader.get('metax_soa_fp32') and reader['family'] in ('ggml_routed_matvec', 'ggml_routed_matvec_batch'):
            routes *= leaf.get('batch', 1)
        soa_symbols[program['symbol']] = ceil(leaf['n'], row_tile) * routes
    for launch in launches:
        symbol = launch.get('entry_symbol', launch['symbol'])
        if symbol in soa_symbols:
            if launch['num_warps'] != 4:
                raise CodegenError('C550 SoA decode requires four wave64s.')
            launch['grid'] = [soa_symbols[symbol], 1, 1]
            if compact_kquant or module.metadata.get('metax_soa_stage1') is True:
                launch['num_stages'] = 1
    if (module.metadata.get('native_gguf_decode') is not True
            or module.metadata.get('vocab_size') != 248320 or not descriptor.get('metax_readonly_soa', {}).get('buffers')):
        return
    from flagmega.ir import verify_buffer_plan

    plan = verify_buffer_plan(module)

    def buffer(call, role, formal):
        binding, = next(arg['buffers'] for arg in call[role] if arg['formal'] == formal)
        return binding

    def root(binding):
        result = plan.buffer_map[binding['actual']]
        while result.alias_of is not None:
            result = plan.buffer_map[result.alias_of]
        return result

    fused = False
    for i in reversed(range(len(launches) - 2)):
        head, partials, finalize = launches[i:i + 3]
        if partials.get('kernel_phase') != 'partials' or finalize.get('kernel_phase') != 'finalize':
            continue
        head_program = by_symbol[head['entry_symbol']]
        if len(head_program['render_calls']) != 1:
            continue
        call, = head_program['render_calls']
        leaf = call.get('leaf', {})
        if (call.get('family') not in ('ggml_matvec', 'ggml_matvec_batch') or leaf.get('encoding') != 'Q6_K'
                or leaf.get('k') != 2048 or leaf.get('n') != 248320
                or not call.get('metax_soa_weights')
                or root(buffer(call, 'inputs', 'weight')).storage != 'rdata'
                or root(buffer(call, 'inputs', 'weight')).weight_key.split('.', 1)[0] != 'w_output_weight'):
            continue
        sampler, = by_symbol[partials['entry_symbol']]['render_calls']
        final_program = by_symbol[finalize['entry_symbol']]
        final_call, = final_program['render_calls']
        batch = leaf.get('batch', 1)
        logits = buffer(call, 'outputs', 'result')
        sampler_logits = buffer(sampler, 'inputs', 'logits')
        if (sampler['family'] != 'greedy_sample' or final_call['call'] != sampler['call']
                or root(logits).id != root(sampler_logits).id
                or sampler['result_capacity'] != batch or sampler['vocab_size'] != leaf['n']
                or head['argument_bindings'] != partials['argument_bindings']
                or head['argument_bindings'] != finalize['argument_bindings']):
            raise CodegenError('The persistent head requires a shared canonical logits/sampler frame.')
        count = int(module.metadata.get('metax_head_partials', 416))
        if count not in (416, 832, 1664):
            raise CodegenError('Invalid C550 persistent head partition count.')
        for formal, dtype in (('partial_max', 'float32'), ('partial_index', 'int32')):
            abi = buffer(sampler, 'workspaces', formal)['abi']
            if (tuple(abi['logical_shape']) != (batch, count) or abi['scalar_dtype'] != dtype
                    or tuple(abi['scalar_storage_strides']) != (count, 1)):
                raise CodegenError('The persistent head requires two typed partial buffers matching its grid.')
        scratch = [root(buffer(sampler, 'workspaces', formal)) for formal in ('partial_max', 'partial_index')]
        live_head = [root(buffer(call, 'inputs', 'x')), root(logits)]
        for part in scratch:
            for live in live_head:
                if (part.storage == live.storage and part.function == live.function
                        and max(part.offset, live.offset) < min(part.offset + part.nbytes, live.offset + live.nbytes)):
                    raise CodegenError(f'Persistent Q6_K partial {part.id} at {part.offset}+{part.nbytes} '
                                       f'overlaps {live.id} at {live.offset}+{live.nbytes}.')
        # The partials and head JIT functions share the outer entry frame but
        # can have different formal lists. Add its already bound workspace
        # pointers from the sampler without changing the physical entry ABI.
        # The existing FP32 arena is large enough for compact bytes. The
        # physical alias proof covers both the producer and all its readers.
        if leaf.get('compact_q8k_elements'):
            call['metax_head_compact'] = True
        producer_program = by_symbol.get(launches[i - 1].get('entry_symbol')) if i else None
        if producer_program is not None and len(producer_program['render_calls']) == 1:
            producer, = producer_program['render_calls']
            producer_leaf = producer.get('leaf', {})
            if (producer.get('family') == 'ggml_prepare_activation'
                    and producer_leaf.get('mode') == 'q8_k_signed_max_f32_scale'
                    and producer_leaf.get('length') == batch * leaf['k']
                    and not producer_leaf.get('gated_prepare')
                    and not producer_leaf.get('compact_q8_elements')
                    and not producer_leaf.get('compact_q8k_elements')):
                prepared = buffer(producer, 'outputs', 'result')
                activation = buffer(call, 'inputs', 'x')
                producer_root, activation_root = root(prepared), root(activation)
                activation_consumers = tuple(site for site in module.nodes if producer['call'] in site.inputs)
                if (producer_root.id == activation_root.id and activation_consumers
                        and {site.id for site in activation_consumers} == {call['call']}
                        and prepared['abi'].get('view_byte_offset', 0) == 0
                        and activation['abi'].get('view_byte_offset', 0) == 0):
                    if not call.get('metax_head_reference_order'):
                        producer['metax_head_compact'] = leaf['k']
                        call['metax_head_compact'] = True
        call['metax_persistent_head'] = {'grid': count, 'emit_logits': descriptor['emit_logits'],
                                        'partial_max': sampler['partial_max'],
                                        'partial_index': sampler['partial_index']}
        if module.metadata.get('metax_head_xpose') is True:
            if count == 416 or not call.get('metax_head_compact') or call.get('metax_head_reference_order'):
                raise CodegenError('Transpose head requires compact non-reference activation and 832/1664 partials.')
            call['metax_head_xpose'] = True
        elif count != 416:
            call.update(metax_head_wave=True, metax_register_capped=True)
        final_call['metax_persistent_finalize'] = count
        head['grid'] = [count, 1, 1]
        finalize['grid'] = [1, 1, 1]
        removed = partials['entry_symbol']
        del launches[i + 1]
        programs = [program for program in programs if program['symbol'] != removed]
        descriptor['programs'] = programs
        fused = True
    if not fused and not module.metadata.get('speculative_decode_phase'):
        raise CodegenError('The native GGUF TLE artifact has no compatible persistent Q6_K LM head.')
