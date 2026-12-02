"""Transactional owner for the address-only T4/T5 snapshot artifacts."""
import torch
import triton
import triton.language as tl
from loop_common import STATE, build

@triton.jit
def commit_state(Conv, Rec, Row, C:tl.constexpr, R:tl.constexpr, B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    row=tl.load(Row)
    # Copy integer words, preserving BF16/FP32 bits including signed zero.
    if tl.program_id(0)<tl.cdiv(C,B):
        tl.store(Conv+i,tl.load(Conv+row*C+i,i<C,0),i<C)
    else:
        i=i-tl.cdiv(C,B)*B
        tl.store(Rec+i,tl.load(Rec+row*R+i,i<R,0),i<R)

@triton.jit
def commit_kv(KV, Base, Length, Row, BLOCK:tl.constexpr, LAYERS:tl.constexpr, WIDTH:tl.constexpr, B:tl.constexpr, T:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    base=tl.load(Base); n=tl.load(Row)
    total=T*LAYERS*2*WIDTH
    token=i//(LAYERS*2*WIDTH)
    rest=i%(LAYERS*2*WIDTH)
    layer=rest//(2*WIDTH); pair=(rest//WIDTH)%2; feature=rest%WIDTH
    slot=base+token
    offset=((slot//BLOCK*LAYERS+layer)*2+pair)*BLOCK*WIDTH+(slot%BLOCK)*WIDTH+feature
    tl.store(KV+offset,0,(i<total)&(token>=n))
    if tl.program_id(0)==0: tl.store(Length,base+n)

class Verification:
    def __init__(self,owner): self.owner=owner; self.committed=False; self.closed=False
    @property
    def greedy_tokens(self): return tuple(self.owner.greedy.cpu().tolist())
    def commit_rows(self,n):
        if self.closed or self.committed or type(n) is not int or not 1<=n<=self.owner.T: raise ValueError('Invalid prefix commit')
        self.owner.row.fill_(n)
        self.owner.commit_graph.replay()
        self.committed=True
    def commit_rows_device(self):
        """The acceptance kernel has selected a validated prefix row."""
        if self.closed or self.committed: raise ValueError('Invalid prefix commit')
        self.owner.commit_graph.replay()
        self.committed=True
    def close(self):
        if self.closed: return
        if not self.committed:
            self.owner.row.zero_()
            self.owner.commit_graph.replay()
        self.owner.active=False; self.closed=True

class Target:
    supports_batched_prefix_commit=True
    def __init__(self,path,shared=None,T=4):
        self.T=T
        self.runtime,self.values,self.args,self.owners=build(path,snapshots=True,shared=shared)
        self.greedy_name=next(k for k in self.values if k.split('.')[0]=='next_token')
        self.greedy=self.values[self.greedy_name]
        assert self.greedy.numel()==T,'Target greedy output row count differs'
        self.active=False;self.forward_count=0
        self.row=torch.ones(1,dtype=torch.int32,device='cuda')
        self.base=torch.zeros(1,dtype=torch.int32,device='cuda')
        # Own the full per-row snapshot allocations. Runtime gets the exact shaped live views.
        c=self.owners[STATE[0]].view(torch.int32).reshape(-1)
        r=self.owners[STATE[1]].view(torch.int32).reshape(-1)
        kv=self.values['paged_state.kv_caches']; shape=kv.shape
        self.commit_launch=lambda: self._commit(c,r,kv,shape)
        self.commit_launch()
        self.commit_graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.commit_graph): self.commit_launch()
        self.verify_graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.verify_graph):
            self.base.copy_(self.values['paged_state.seq_lens'])
            self.values['paged_state.slot_mapping'].copy_(self.base)
            self.runtime.run_into(*self.args)
        torch.cuda.synchronize()
        self.reset()
    def _commit(self,c,r,kv,shape):
        C=self.values[STATE[0]].numel()//2;R=self.values[STATE[1]].numel()
        commit_state[(triton.cdiv(R,1024)+triton.cdiv(C,1024),)](c,r,self.row,C,R,1024)
        block=shape[3];layers=shape[1];width=kv.numel()//(shape[0]*layers*2*block)
        commit_kv[(triton.cdiv(self.T*layers*2*width,256),)](kv.reshape(-1),self.base,self.values['paged_state.seq_lens'],self.row,block,layers,width,256,self.T)
    def reset(self):
        for k in (*STATE,'paged_state.kv_caches','paged_state.seq_lens'): self.values[k].zero_()
        self.base.zero_();self.active=False
    def verify_many(self,tokens):
        if self.active: raise ValueError('A verify is already active')
        if isinstance(tokens,torch.Tensor): self.values['input_ids'].copy_(tokens.reshape(self.T))
        else:
            if len(tokens)!=self.T: raise ValueError(f'T={self.T} requires exactly {self.T} inputs')
            self.values['input_ids'].copy_(torch.tensor(tokens,dtype=torch.int32,device='cuda'))
        self.verify_graph.replay();self.active=True;self.forward_count+=1
        return Verification(self)
