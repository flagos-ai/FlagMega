"""Untimed byte comparison of the four-row consumer and existing Q8 arithmetic."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import torch
from flagmega.codegen.triton.iq4_q8_four_rows_renderer import ABI, SHAPES, inline_ptx
from flagmega.codegen.triton.iq4_q8_kernels import dp4a_m1
from loop_common import wait_driver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    receipt = dict(preflight=wait_driver(), rows=[], atol=0, rtol=0)
    torch.manual_seed(101)
    for family, (_, n, k) in SHAPES.items():
        f32 = family == 'logits'
        with tempfile.TemporaryDirectory(prefix='flagmega-native-check-') as directory:
            path = Path(directory)/'kernel.py'
            path.write_text('import triton\nimport triton.language as tl\nimport triton.experimental.tle.language.gpu as gpu\n'
                '@triton.jit\ndef kernel(W,Q,Y):\n'
                '    E:tl.constexpr=gpu.BlockEncoding([1],[32],[4],[0])\n'
                '    t=gpu.set_layout(tl.arange(0,128),E)\n'
                '    w=gpu.set_layout(tl.broadcast_to(W.to(tl.uint64),(128,)),E)\n'
                '    q=gpu.set_layout(tl.broadcast_to(Q.to(tl.uint64),(128,)),E)\n'
                '    y=gpu.set_layout(tl.broadcast_to(Y.to(tl.uint64),(128,)),E)\n'
                '    tl.inline_asm_elementwise('+inline_ptx(n,k,0,int(f32))+', constraints="=r,l,l,l,l,r", args=[w,q,y,y,t], dtype=tl.int32,is_pure=False,pack=1)\n')
            spec = importlib.util.spec_from_file_location('native_'+family, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            w = torch.randint(0, 256, (n,k//256,136), dtype=torch.uint8, device='cuda')
            q = torch.randint(0, 256, (4,k//32,36), dtype=torch.uint8, device='cuda')
            # Keep nonzero finite half scales while varying every packed dot byte.
            w[:,:,0]=0; w[:,:,1]=0x3c; q[:,:,0]=0; q[:,:,1]=0x3c
            y = torch.empty((4,n), dtype=torch.float32 if f32 else torch.bfloat16, device='cuda')
            reference = torch.empty_like(y)
            compiled = module.kernel[(n//2,)](w,q,y,num_warps=4,maxnreg=80,
                enable_static_shared=True,ptx_options='--minnctapersm=6',enable_fp_fusion=False,consumer_barrier_abi=ABI)
            dp4a_m1[(n,)](q,w,w,reference,reference,N=n,K=k,ROWS=4,MODE=0,
                num_warps=4,maxnreg=80,enable_static_shared=True,enable_fp_fusion=False)
            torch.cuda.synchronize()
            different = int((y.view(torch.uint8) != reference.view(torch.uint8)).sum())
            finite = bool(torch.isfinite(y).all())
            receipt['rows'].append(dict(family=family,different_bytes=different,finite=finite,
                registers=compiled.n_regs,static_shared_bytes=compiled.metadata.static_shared))
            args.output.write_text(json.dumps(receipt,indent=2)+'\n')
            assert different == 0 and finite, family+' native byte gate failed'
            del w,q,y,reference,compiled
    receipt.update(status='PASS',nan=0)
    args.output.write_text(json.dumps(receipt,indent=2)+'\n')


if __name__ == '__main__':
    main()
