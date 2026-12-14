"""Scope the header transport rewrite to NextN draft n117."""
from flagmega.errors import CodegenError


def project(d):
    defs = {p['symbol']:p for p in d['programs']}
    hits = 0
    for k in d['kernels']:
        if k['calls'] != ['n117'] or k['call_path']:
            continue
        c, = defs[k['entry_symbol']]['render_calls']; a = c['leaf']
        if (k['grid'],k['num_warps'],k['num_stages'],a['encoding'],a['k'],a['n'],a['batch']) != ([260,1,1],4,1,'Q5_K',8192,260,1) or not c.get('metax_hc_down_q5_dual') or c.get('metax_soa_panel16'):
            raise CodegenError('NextN HC requires the n117 row owner')
        c['metax_nextn_hc_header'] = True
        hits += 1
    if hits != 1:
        raise CodegenError(f'NextN HC inventory: {hits}')
