"""Scope the exact ordered attention rewrite to the two NextN drafts."""
from flagmega.errors import CodegenError


def project(d):
    defs = {p['symbol']: p for p in d['programs']}
    expected = {'n39','n110'}; hits = set()
    for k in d['kernels']:
        if not k['calls'] or len(k['calls']) != 1 or k['calls'][0] not in expected or k['call_path']:
            continue
        n, = k['calls']; c, = defs[k['entry_symbol']]['render_calls']; a = c['leaf']
        if (k['grid'], k['num_warps'], c['family'], a['layers'], a['capacity'], a['page_size'], a['width'], a['heads'], a['kv_heads']) != ([16,1,1],4,'decode_qsa_sparse_attend_gate_batch',1,512,256,256,16,2) or not all(a.get(x) for x in ('qsa_ordered_v4','all_visible','ordered_pool_walk')) or n in hits:
            raise CodegenError(f'NextN QSA requires the ordered draft leaf: {n}')
        c['metax_qsa_schedule'] = c['metax_nextn_attention_direct'] = True
        hits.add(n)
    if hits != expected:
        raise CodegenError(f'NextN QSA inventory: {hits}')
