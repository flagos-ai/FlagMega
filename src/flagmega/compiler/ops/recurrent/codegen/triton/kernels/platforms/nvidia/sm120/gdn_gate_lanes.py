# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 primitives shared by GDN convolution and recurrence."""

import triton
import triton.language as tl


@triton.jit
def _packets(word):
    # A 16-bit half contains four nibble selectors. Clear the sign-extension
    # bit in each selector before addressing either half of the IQ4_NL table.
    return tl.inline_asm_elementwise("""
{
.reg .b32 sel, idx, lo, hi, t0, t1;
and.b32 sel,$2,0x88888888;
shr.u32 sel,sel,1;
or.b32 sel,sel,0x32103210;
and.b32 idx,$2,0x7777;
prmt.b32 lo,0xbfad9881,0xf6eaddcf,idx;
prmt.b32 hi,0x26190d01,0x71594535,idx;
prmt.b32 t0,lo,hi,sel;
shr.u32 sel,sel,16;
shr.u32 idx,$2,16;
and.b32 idx,idx,0x7777;
prmt.b32 lo,0xbfad9881,0xf6eaddcf,idx;
prmt.b32 hi,0x26190d01,0x71594535,idx;
prmt.b32 t1,lo,hi,sel;
prmt.b32 $0,t0,t1,0x6420;
prmt.b32 $1,t0,t1,0x7531;
}""", constraints="=r,=r,r", args=[word], dtype=(tl.int32, tl.int32),
        is_pure=True, pack=1)


@triton.jit
def _reduce_glu(gate, up):
    return tl.inline_asm_elementwise("""
{
.reg .f32 pg, pu, vg, vu;
mov.f32 pg,$2;
mov.f32 pu,$3;
shfl.sync.bfly.b32 vg,pg,16,0x1f,0xffffffff;
shfl.sync.bfly.b32 vu,pu,16,0x1f,0xffffffff;
add.rn.f32 pg,pg,vg;
add.rn.f32 pu,pu,vu;
shfl.sync.bfly.b32 vg,pg,8,0x1f,0xffffffff;
shfl.sync.bfly.b32 vu,pu,8,0x1f,0xffffffff;
add.rn.f32 pg,pg,vg;
add.rn.f32 pu,pu,vu;
shfl.sync.bfly.b32 vg,pg,4,0x1f,0xffffffff;
shfl.sync.bfly.b32 vu,pu,4,0x1f,0xffffffff;
add.rn.f32 pg,pg,vg;
add.rn.f32 pu,pu,vu;
shfl.sync.bfly.b32 vg,pg,2,0x1f,0xffffffff;
shfl.sync.bfly.b32 vu,pu,2,0x1f,0xffffffff;
add.rn.f32 pg,pg,vg;
add.rn.f32 pu,pu,vu;
shfl.sync.bfly.b32 vg,pg,1,0x1f,0xffffffff;
shfl.sync.bfly.b32 vu,pu,1,0x1f,0xffffffff;
add.rn.f32 pg,pg,vg;
add.rn.f32 pu,pu,vu;
mov.f32 $0,pg;
mov.f32 $1,pu;
}""", constraints="=f,=f,f,f", args=[gate, up], dtype=(tl.float32, tl.float32),
        is_pure=False, pack=1)
