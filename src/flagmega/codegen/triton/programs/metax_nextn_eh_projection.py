"""Typed blk.40 EH header/schedule specialization for NextN."""
from flagmega.errors import CodegenError


def project(d):
    defs = {p['symbol']: p for p in d['programs']}
    expect = {'n17': (4, 128), 'n88': (4, 128), 'n815': (8, 256)}
    hits = set()
    for k in d['kernels']:
        if len(k['calls']) != 1 or k['calls'][0] not in expect or k['call_path']:
            continue
        n, = k['calls']
        c, = defs[k['entry_symbol']]['render_calls']
        a = c['leaf']; m, grid = expect[n]
        if (a['encoding'], a['k'], a['n'], a['batch'], k['grid'], k['num_warps']) != ('Q5_K',4096,2048,m,[grid,1,1],4) or not (c.get('metax_nextn_eh_matrix') and c.get('metax_soa_panel16')) or n in hits:
            raise CodegenError(f'NextN EH requires the NextN panel contract: {n}')
        c['metax_nextn_eh_projection'] = True
        k['num_stages'] = 2
        hits.add(n)
    if hits != expect.keys():
        raise CodegenError(f'NextN EH inventory: {hits}')
