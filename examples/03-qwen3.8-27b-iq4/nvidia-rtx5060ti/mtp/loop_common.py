"""Tensor ownership and GPU admission for the tutorial speculative loop."""
import json
import os
import subprocess
import time
from pathlib import Path
import torch
from flagmega.ir import VectorType
from flagmega.runtime import load, SharedReadonlyPool
STATE = ('gdn_state.convolution', 'gdn_state.recurrent')

def admission():
    free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
    pids = [int(p) for p in subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).split()]
    if any(p != os.getpid() for p in pids):
        raise RuntimeError(f'Other compute PIDs on GPU: {pids}')
    return dict(free_mib=free, compute_pids=pids)

def wait_driver():
    record = admission()
    if record['free_mib'] < 15700:
        raise RuntimeError(f'Insufficient free GPU memory: {record}')
    return record

def admitted_shared(nbytes):
    """Reserve before long CPU byte audits; binding still verifies every claim."""
    shared=SharedReadonlyPool(nbytes,device='cuda:0')
    while True:
        free,total=torch.cuda.mem_get_info()
        pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
        if free<15*2**30 or any(int(pid)!=os.getpid() for pid in pids):
            print('Waiting for shared GPU reservation:',free,pids,flush=True);time.sleep(10);continue
        try:
            shared.tensor=torch.zeros(nbytes,dtype=torch.uint8,device='cuda:0')
            torch.cuda.synchronize()
            return shared
        except torch.OutOfMemoryError:
            # An unrelated process can race a read-only free-memory query.
            # No model or timing result exists yet; wait and retry admission.
            torch.cuda.empty_cache();print('GPU reservation raced another allocation; waiting',flush=True);time.sleep(10)
def build(path,snapshots=False,shared=None):
    runtime=load(path)
    if shared is None:
        nbytes=next(int(p['nbytes']) for p in runtime.runtime_binding['pools'] if p['storage']=='rdata')
        shared=admitted_shared(nbytes)
    runtime.load('cuda:0',shared_rdata=shared)
    values={}; owners={}
    for a in runtime.external_arguments:
        b=runtime.buffer_plan.buffer_map[a['buffer']]
        lanes=b.dtype.lanes if isinstance(b.dtype,VectorType) else ()
        scalar=b.dtype.elem_type if lanes else b.dtype
        shape=(*b.shape,*lanes)
        if snapshots and b.id in STATE:
            owners[b.id]=torch.zeros((values['input_ids'].numel()+1,*shape),dtype=getattr(torch,scalar.value),device='cuda')
            values[b.id]=owners[b.id][0]
        else: values[b.id]=torch.zeros(shape,dtype=getattr(torch,scalar.value),device='cuda')
    values['paged_state.block_table'].copy_(torch.arange(values['paged_state.block_table'].numel(),dtype=torch.int32,device='cuda').reshape_as(values['paged_state.block_table']))
    rows=values['input_ids'].numel()
    values['paged_state.query_start_loc'].copy_(torch.tensor([0,rows],dtype=torch.int32,device='cuda'))
    args=tuple(values[a['buffer']] for a in runtime.external_arguments)
    runtime.prepare(*args)
    for key in ('workspace','block_local_data'): runtime._pool_values[key].zero_()
    return runtime,values,args,owners

def forward(runtime,values,args,tokens):
    values['input_ids'].copy_(torch.tensor(tokens,dtype=torch.int32,device='cuda'))
    values['paged_state.slot_mapping'].copy_(values['paged_state.seq_lens'])
    runtime.run_into(*args)

def state_cpu(values):
    return {k:values[k].cpu().clone() for k in (*STATE,'paged_state.kv_caches','paged_state.seq_lens')}
