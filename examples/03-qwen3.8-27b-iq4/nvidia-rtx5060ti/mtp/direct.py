"""KV-only append using the admitted draft's unchanged prepared programs.

Committed KV is never a proposal output. Proposals use a separate scratch KV.
An append is one captured, ordered pass over n verified (token, preceding
target-hidden) pairs. Row kernels retain the exact M1 arithmetic/CTA schedules;
this is not an N-row GEMM or n full draft re-decodes.
"""
import torch
import triton
import triton.language as tl

KV_PROGRAMS = (*range(8), *range(9, 15))

@triton.jit
def finite_scan(X, Flag, N:tl.constexpr, B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(X+i,i<N,0).to(tl.float32)
    bad=tl.sum(((x!=x)|(tl.abs(x)==float('inf'))).to(tl.int32),0)
    if bad>0: tl.atomic_or(Flag,1)

def scan(x,flag):
    finite_scan[(triton.cdiv(x.numel(),1024),)](x,flag,x.numel(),1024)

class DirectDraft:
    def __init__(self,r,v,call,flag):
        self.r,self.v,self.call,self.flag=r,v,call,flag
        self.committed=dict(v)
        for k in ('paged_state.kv_caches','paged_state.seq_lens',
                  'paged_state.slot_mapping','paged_state.query_start_loc'):
            self.committed[k]=torch.zeros_like(v[k])
        self.committed['paged_state.query_start_loc'].copy_(v['paged_state.query_start_loc'])
        self.update_call=tuple(self.committed[a['buffer']] for a in r.external_arguments)
        outputs=r.buffer_plan.function_map[r.ir_module.entry].outputs
        self.logits=v[outputs[0][1][0]]
        self.hidden=v[outputs[2][1][0]]
        assert len(r._prepared)==29 and r._program_dag is None
        assert not r._dynamic_descriptor_indices
        assert [r.codegen['kernels'][i]['entry_symbol'] for i in KV_PROGRAMS]==[
            f'flagmega_main_program_{i}' for i in KV_PROGRAMS]

    def reset(self):
        for values in (self.v,self.committed):
            for k in ('paged_state.kv_caches','paged_state.seq_lens','paged_state.slot_mapping'):
                values[k].zero_()

    def begin_proposals(self):
        self.v['paged_state.kv_caches'].copy_(self.committed['paged_state.kv_caches'])
        self.v['paged_state.seq_lens'].copy_(self.committed['paged_state.seq_lens'])

    def forward(self):
        self.v['paged_state.slot_mapping'].copy_(self.v['paged_state.seq_lens'])
        self.r.run_into(*self.call)
        for x in (self.logits,self.hidden,self.v['paged_state.kv_caches']):scan(x,self.flag)

    def append_row(self,token,previous_target_hidden,full=False):
        self.v['input_ids'].copy_(token)
        self.v['hidden_input'].copy_(previous_target_hidden.reshape_as(self.v['hidden_input']))
        self.committed['paged_state.slot_mapping'].copy_(self.committed['paged_state.seq_lens'])
        # 12 writes normalized/rotated K. 14 writes V and advances the length.
        # 8 prepares Q, which cannot influence K or V; 15..28 are downstream.
        if full:
            self.r.run_into(*self.update_call)
            scan(self.logits,self.flag);scan(self.hidden,self.flag)
        else:
            for i in KV_PROGRAMS:self.r._prepared[i].launch(*self.update_call)
        scan(self.committed['paged_state.kv_caches'],self.flag)

    def capture(self,candidates,pending,hprev,hrows,k,full=False):
        proposal=torch.cuda.CUDAGraph()
        with torch.cuda.graph(proposal):
            self.begin_proposals()
            candidates[:1].copy_(pending)
            self.v['hidden_input'].copy_(hprev)
            for i in range(k):
                self.v['input_ids'].copy_(candidates[i:i+1])
                self.forward()
                candidates[i+1:i+2].copy_(self.v['next_token'])
                self.v['hidden_input'].copy_(self.hidden.reshape_as(self.v['hidden_input']))
        updates={}
        for n in range(1,k+2):
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for i in range(n):self.append_row(candidates[i:i+1],hprev if i==0 else hrows[i-1:i],full=full)
                hprev.copy_(hrows[n-1:n])
            updates[n]=g
        return proposal,updates
