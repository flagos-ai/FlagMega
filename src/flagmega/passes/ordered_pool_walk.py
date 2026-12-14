from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import verify_module
from flagmega.ir.distributed_inference import tensor_of


def prove(attrs, types):
    query, _, _, pages = map(tensor_of, types[:4])
    if any(not axis.is_fixed for axis in query.shape) or len(query.shape) != 2:
        raise IRVerificationError('Ordered pools require a fixed heads-by-width query')
    width = query.shape[1].fixed_value
    page = attrs.get('page_size')
    pool = attrs.get('pool_size')
    kv_heads = attrs.get('kv_heads')
    layers = attrs.get('layers')
    if any(type(value) is not int or value <= 0 for value in (page, pool, kv_heads, layers)):
        raise IRVerificationError('Ordered pools require positive static dimensions')
    if not pool <= page or page % pool:
        raise IRVerificationError('Ordered pools require aligned pages')
    if len(pages.shape) != 1 or not pages.shape[0].is_fixed:
        raise IRVerificationError('Ordered pools require a fixed page table')
    capacity = pages.shape[0].fixed_value * page
    if not 0 < capacity < (1 << 31) - 1:
        raise IRVerificationError('Ordered pools require signed 32-bit capacity')
    if capacity * kv_heads * width >= 1 << 31:
        raise IRVerificationError('Ordered pools require a checked signed 32-bit slot range')


def plan(module):
    if module.stage != 'imported':
        raise IRVerificationError('Ordered pools require imported SSA')
    nodes = []
    for node in module.nodes:
        if node.op == 'nn.decode_sparse_paged_attention':
            if node.effect.kind.value != 'read':
                raise IRVerificationError('Ordered pools require readonly attention')
            prove(node.attrs, [module.node_map[value].type for value in node.inputs])
            node = replace(node, attrs={**node.attrs, 'ordered_pool_walk': True})
        nodes.append(node)
    return verify_module(replace(
        module,
        nodes=tuple(nodes),
        metadata={**module.metadata, 'ordered_pool_walk': 'v1'},
    ))
