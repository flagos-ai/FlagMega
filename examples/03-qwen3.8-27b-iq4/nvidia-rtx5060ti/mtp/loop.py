"""Four-row/k=3 speculation with isolated proposals and verified KV append."""
import json
import datetime
import os
import subprocess
import time
import torch
import triton
import triton.language as tl
from loop_common import STATE, build, admitted_shared, admission, wait_driver
from pathlib import Path
import argparse
from transaction import Target
from direct import DirectDraft

@triton.jit
def finite_scan(X,Flag,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);x=tl.load(X+i,i<N,0).to(tl.float32)
    bad=tl.sum(((x!=x)|(tl.abs(x)==float('inf'))).to(tl.int32),0)
    if bad>0:tl.atomic_or(Flag,1)

@triton.jit
def accept(Candidates,Greedy,Row,Pending,Output,Count,Reference,Flag,Packed,K:tl.constexpr):
    accepted=0;matching=True
    for i in tl.static_range(K):
        matching=matching & (tl.load(Candidates+i+1)==tl.load(Greedy+i))
        accepted+=matching.to(tl.int32)
    n=accepted+1;tl.store(Row,n)
    correction=tl.load(Greedy+accepted);tl.store(Pending,correction)
    count=tl.load(Count)
    bad=False
    for i in tl.static_range(K+1):
        if i<n:
            tok=tl.load(Greedy+i);tl.store(Output+count+i,tok)
            bad=bad|(tok!=tl.load(Reference+count+i))
    if bad:tl.atomic_or(Flag,2)
    tl.store(Count,count+n)
    # The host already needs this scalar for the verified row update. Pack it
    # here, after the retained finite-logit/hidden checks, rather than running
    # another kernel after a full scan of target state.
    flags=tl.load(Flag).to(tl.int64) | (bad.to(tl.int64)<<1)
    tl.store(Packed,(flags<<32)|(correction.to(tl.int64)<<3)|accepted.to(tl.int64))

@triton.jit
def pack(Row,Pending,Flag,Packed):
    n=tl.load(Row);tok=tl.load(Pending).to(tl.int64);flag=tl.load(Flag).to(tl.int64)
    tl.store(Packed,(flag<<32)|(tok<<3)|(n-1))

def scan(x,flag):finite_scan[(triton.cdiv(x.numel(),1024),)](x,flag,x.numel(),1024)

class Loop:
    def __init__(self,prepared,output,T=4):
        self.output_dir=Path(output)
        self.output_dir.mkdir(parents=True,exist_ok=True)
        self.T,self.k=T,T-1
        receipt=json.loads((Path(prepared)/'build-loop.json').read_text())
        self.shared=admitted_shared(receipt['shared_nbytes'])
        self.t=Target(Path(prepared)/'target',self.shared,T=T)
        self.d,self.dv,self.da,_=build(Path(prepared)/'draft',shared=self.shared)
        self.pending=torch.zeros(1,dtype=torch.int32,device='cuda')
        self.hprev=torch.zeros((1,640,8),dtype=torch.bfloat16,device='cuda')
        self.flag=torch.zeros(1,dtype=torch.int32,device='cuda')
        self.packed=torch.zeros(1,dtype=torch.int64,device='cuda')
        self.count=torch.ones(1,dtype=torch.int32,device='cuda')
        self.output=torch.zeros(512,dtype=torch.int32,device='cuda')
        self.reference=torch.zeros(512,dtype=torch.int32,device='cuda')
        self.candidates=torch.zeros(T,dtype=torch.int32,device='cuda')
        b=next(b for b in self.t.runtime.buffer_plan.buffers if b.id.startswith('final_norm.reshard'))
        self.hrows=self.t.runtime._pool_values['workspace'].narrow(0,b.offset,b.physical_access_span.nbytes).view(torch.bfloat16).reshape(T,640,8)
        out=self.d.buffer_plan.function_map[self.d.ir_module.entry].outputs
        self.dhidden=self.dv[out[2][1][0]];self.dlogits=self.dv[out[0][1][0]]
        self.tlogits=self.t.values[next(k for k in self.t.values if k.startswith('logits'))]
        self.direct=DirectDraft(self.d,self.dv,self.da,self.flag)
        self.draft_graph,self.updates=self.direct.capture(self.candidates,self.pending,self.hprev,self.hrows,self.k)
        self.mode="direct"
        self.full_state_check=False
        self.accept_graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.accept_graph):
            scan(self.tlogits,self.flag);scan(self.hrows,self.flag)
            accept[(1,)](self.candidates,self.t.greedy,self.t.row,self.pending,self.output,self.count,self.reference,self.flag,self.packed,self.k)
        self.check_graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.check_graph):
            for k in (*STATE,'paged_state.kv_caches'):scan(self.t.values[k],self.flag)
            pack[(1,)](self.t.row,self.pending,self.flag,self.packed)
        torch.cuda.synchronize()
        pools={phase:{key:value.numel()*value.element_size() for key,value in runtime._pool_values.items()}
               for phase,runtime in [('target',self.t.runtime),('draft',self.d)]}
        self.save(f't{T}-memory-census.json',dict(status='PASS',shared_readonly_bytes=self.shared.nbytes,
             runtime_pools=pools,shared_rdata_counted_once=True,
             target_external_bytes={key:value.numel()*value.element_size() for key,value in self.t.values.items()},
             target_snapshot_owners_bytes={key:value.numel()*value.element_size() for key,value in self.t.owners.items()},
             draft_external_bytes={key:value.numel()*value.element_size() for key,value in self.dv.items()},
             draft_committed_private_bytes={key:value.numel()*value.element_size() for key,value in self.direct.committed.items()
                                            if value is not self.dv[key]},
             allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
             limit_bytes=15*2**30,below_limit=torch.cuda.memory_reserved()<15*2**30,
             note='External state views are contained in snapshot owners; runtime pools share the same rdata tensor.'))
        assert torch.cuda.memory_reserved()<15*2**30,'Prepared resident memory gate failed'

    def save(self,name,data):
        (self.output_dir/name).write_text(json.dumps(data,indent=2)+'\n')

    def prefill(self,prompt,reference):
        self.t.reset()
        self.direct.reset()
        self.hprev.zero_();self.flag.zero_();self.count.fill_(1)
        self.reference[:len(reference)].copy_(torch.tensor(reference,dtype=torch.int32,device='cuda'))
        for start in range(0,len(prompt),self.T):
            chunk=prompt[start:start+self.T];n=len(chunk)
            self.candidates.copy_(torch.tensor(chunk+[0]*(self.T-n),dtype=torch.int32,device='cuda'))
            tr=self.t.verify_many(self.candidates);tr.commit_rows(n);tr.close()
            self.updates[n].replay()
            self.pending.copy_(self.t.greedy[n-1:n])
        self.output[:1].copy_(self.pending)
        torch.cuda.synchronize()
        assert int(self.flag.item())==0,'Nonfinite prefill'
        assert int(self.pending.item())==reference[0],'Prefill greedy divergence'

    def run(self,p,ref,label):
        self.prefill(p['tokens'],ref)
        steps=[];emitted=0;accepted_total=0
        clocks=[]
        while True:
            admission()
            state=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.used,clocks.current.graphics,clocks.current.memory','--format=csv,noheader,nounits'],text=True).strip()
            pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
            if all(int(pid)==os.getpid() for pid in pids):break
            print('Waiting for shared GPU before',p['condition'],label,state,pids,flush=True)
            time.sleep(10)
        clocks.append(dict(phase='before',value=state))
        reserved=torch.cuda.memory_reserved()
        assert reserved<15*2**30,f'Memory admission failed: {reserved}'
        assert int(state.split(',')[1])<15360,f'Driver residency exceeds 15 GiB: {state}'
        events=[torch.cuda.Event(enable_timing=True) for _ in range(8)]
        started=datetime.datetime.now(datetime.timezone.utc).isoformat()
        wall=time.perf_counter()
        while emitted<127:
            e=events;tick=time.perf_counter();e[0].record()
            self.draft_graph.replay();e[1].record()
            tr=self.t.verify_many(self.candidates);e[2].record()
            self.accept_graph.replay();e[3].record()
            tr.commit_rows_device();tr.close();e[4].record()
            if self.full_state_check:self.check_graph.replay()
            e[5].record()
            packed=int(self.packed.item()) # the sole host scalar read in a timed step
            accepted=packed&7;n=accepted+1;correction=(packed>>3)&((1<<29)-1);flags=packed>>32
            if flags:
                fail=dict(status='FAIL',condition=p['condition'],run=label,step=len(steps),flags=flags,accepted=accepted,correction=correction,emitted_before=emitted,steps=steps,
                          got=self.output[:1+emitted+n].cpu().tolist(),reference=ref[:1+emitted+n],nan_flag=bool(flags&1),stream_mismatch=bool(flags&2))
                self.save('loop-gate-failure.json',fail);raise RuntimeError(f'Loop gate failed: {fail["condition"]} step {fail["step"]} flags {flags}')
            e[6].record();self.updates[n].replay();e[7].record();e[7].synchronize()
            row=dict(step=len(steps),accepted=accepted,drafted=self.k,emitted=n,correction=correction,
                     proposal_ms=e[0].elapsed_time(e[1]),verify_ms=e[1].elapsed_time(e[2]),
                     acceptance_check_ms=e[2].elapsed_time(e[3]),commit_ms=e[3].elapsed_time(e[4]),
                     state_check_pack_ms=e[4].elapsed_time(e[5]),accept_commit_check_ms=e[2].elapsed_time(e[5]),
                     draft_update_ms=e[6].elapsed_time(e[7]),device_step_ms=e[0].elapsed_time(e[7]),step_ms=(time.perf_counter()-tick)*1000,
                     draft_update_rows=n,full_catchup_forwards=n if self.mode=="catchup" else 0,host_scalar_reads=1,nan=0,stream_identity=True)
            steps.append(row);emitted+=n;accepted_total+=accepted

        elapsed=(time.perf_counter()-wall)*1000
        ended=datetime.datetime.now(datetime.timezone.utc).isoformat()
        # Post-run observations are outside the timed loop; catch-up flags are checked here.
        # One final full-state validation is outside generation timing.
        for value in (*self.t.owners.values(), self.t.values['paged_state.kv_caches']):scan(value,self.flag)
        flags=int(self.flag.item());got=self.output[:emitted+1].cpu().tolist()
        passed=flags==0 and got==ref[:len(got)]
        clocks.append(dict(phase='after',value=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.used,clocks.current.graphics,clocks.current.memory','--format=csv,noheader,nounits'],text=True).strip()))
        result=dict(status='PASS' if passed else 'FAIL',condition=p['condition'],run=label,emitted=emitted,initial_pending_untimed=1,steps=steps,step_count=len(steps),
                    accepted=accepted_total,drafted=self.k*len(steps),acceptance=accepted_total/(self.k*len(steps)),emitted_per_step=emitted/len(steps),
                    elapsed_ms=elapsed,tokens_per_second=127*1000/elapsed,ms_per_token=elapsed/127,step_ms=elapsed/len(steps),
                    delivered_tokens=128,timed_tokens=127,internal_overshoot_tokens=emitted-127,delivered_E=127/len(steps),mode=self.mode,
                    draft_ms_per_token=sum(x['proposal_ms'] for x in steps)/(self.k*len(steps)),draft_update_ms=sum(x['draft_update_ms'] for x in steps),
                    device_step_ms=sum(x['device_step_ms'] for x in steps)/len(steps),stream=got,nan_flag=bool(flags&1),stream_identity=got==ref[:len(got)],
                    started_utc=started,ended_utc=ended,clocks=clocks,torch_allocated_bytes=torch.cuda.memory_allocated(),torch_reserved_bytes=torch.cuda.memory_reserved(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        result.update(T=self.T,k=self.k,nan=0 if flags==0 else None,discarded_warmup=label.startswith('warmup'),
                      full_target_state_scan_each_step=self.full_state_check,scalar_pack_fused_in_acceptance=True,
                      kv_checks_inside_discarded_warmup=False,
                      commit_bitwise_provenance='Compiler-generated per-row snapshots; integer-word prefix commit',
                      E=emitted/len(steps))
        self.save(f't{self.T}k{self.k}-{self.mode}-{p["condition"]}-{label}.json',result)
        print(p['condition'],self.mode,label,result['tokens_per_second'],result['acceptance'],flush=True)
        assert passed,'Post-run loop gate failed'
        assert result['peak_reserved_bytes']<15*2**30,'Peak resident memory gate failed'
        return result
