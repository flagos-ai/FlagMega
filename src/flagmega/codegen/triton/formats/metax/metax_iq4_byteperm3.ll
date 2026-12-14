; Copyright 2026 FlagOS Contributors
; SPDX-License-Identifier: Apache-2.0
; Native MACA helpers. Reassemble with the matching SDK llvm-as.
source_filename = "llvm-link"
target triple = "mxc-metax-macahca"

; Function Attrs: alwaysinline nounwind memory(none)
define i32 @flagmega_iq4_byte_select(i32 %x, i32 %y, i32 %sel) #0 {
  %raw = call i32 @llvm.mxc.byte.perm(i32 %y, i32 %x, i32 %sel)
  ret i32 %raw
}

; Function Attrs: nounwind speculatable willreturn memory(none)
declare i32 @llvm.mxc.byte.perm(i32, i32, i32) #1

; Function Attrs: alwaysinline nounwind memory(none)
define i32 @flagmega_iq4_lut4(i32 %codes) #0 {
  %selector = and i32 %codes, 117901063
  %lo = call i32 @llvm.mxc.byte.perm(i32 -152379953, i32 -1079142271, i32 %selector)
  %hi = call i32 @llvm.mxc.byte.perm(i32 1901675829, i32 639175937, i32 %selector)
  %tablebit = and i32 %codes, 134744072
  %half = lshr i32 %tablebit, 1
  %index = or i32 %half, 50462976
  %result = call i32 @llvm.mxc.byte.perm(i32 %hi, i32 %lo, i32 %index)
  ret i32 %result
}

; Function Attrs: alwaysinline convergent nounwind memory(none)
define i32 @flagmega_mma_i8x16(i32 %a, i32 %b, i32 %lane) #2 {
  %dot = call <4 x i32> @llvm.mxc.mma.i32.16x16x16i8(i32 %a, i32 %b, <4 x i32> zeroinitializer)
  %result = call i32 @flagmega_mma_pick(<4 x i32> %dot, i32 %lane)
  ret i32 %result
}

; Function Attrs: convergent nounwind willreturn memory(none)
declare <4 x i32> @llvm.mxc.mma.i32.16x16x16i8(i32, i32, <4 x i32>) #3

; Function Attrs: alwaysinline nounwind memory(none)
define internal i32 @flagmega_mma_pick(<4 x i32> %v, i32 %lane) #0 {
  %r = and i32 %lane, 3
  %a = extractelement <4 x i32> %v, i32 0
  %b = extractelement <4 x i32> %v, i32 1
  %c = extractelement <4 x i32> %v, i32 2
  %d = extractelement <4 x i32> %v, i32 3
  %ra = icmp eq i32 %r, 0
  %rc = icmp eq i32 %r, 2
  %lo = select i1 %ra, i32 %a, i32 %b
  %hi = select i1 %rc, i32 %c, i32 %d
  %low = icmp ult i32 %r, 2
  %result = select i1 %low, i32 %lo, i32 %hi
  ret i32 %result
}

; Function Attrs: alwaysinline convergent nounwind memory(none)
define i32 @flagmega_mma_i8x32(i32 %a0, i32 %a1, i32 %b0, i32 %b1, i32 %lane) #2 {
  %lo = call <4 x i32> @llvm.mxc.mma.i32.16x16x16i8(i32 %a0, i32 %b0, <4 x i32> zeroinitializer)
  %dot = call <4 x i32> @llvm.mxc.mma.i32.16x16x16i8(i32 %a1, i32 %b1, <4 x i32> %lo)
  %result = call i32 @flagmega_mma_pick(<4 x i32> %dot, i32 %lane)
  ret i32 %result
}

; Function Attrs: alwaysinline convergent nounwind memory(none)
define i32 @flagmega_iq4_mma_sub32(i32 %a, i32 %b0, i32 %b1, i32 %lane) #2 {
  %a0 = call i32 @flagmega_iq4_lut4(i32 %a)
  %shift = lshr i32 %a, 4
  %a1 = call i32 @flagmega_iq4_lut4(i32 %shift)
  %result = call i32 @flagmega_mma_i8x32(i32 %a0, i32 %a1, i32 %b0, i32 %b1, i32 %lane)
  ret i32 %result
}

; Function Attrs: alwaysinline convergent nounwind
define float @flagmega_wave64_sum_desc(float %v, i32 %lane) #4 {
  %bits32 = bitcast float %v to i32
  %peer32 = xor i32 %lane, 32
  %addr32 = shl i32 %peer32, 2
  %shuffled32 = call i32 @llvm.mxc.bsm.bpermute(i32 %addr32, i32 %bits32)
  %value32 = bitcast i32 %shuffled32 to float
  %sum32 = fadd float %v, %value32
  %bits16 = bitcast float %sum32 to i32
  %peer16 = xor i32 %lane, 16
  %addr16 = shl i32 %peer16, 2
  %shuffled16 = call i32 @llvm.mxc.bsm.bpermute(i32 %addr16, i32 %bits16)
  %value16 = bitcast i32 %shuffled16 to float
  %sum16 = fadd float %sum32, %value16
  %bits8 = bitcast float %sum16 to i32
  %peer8 = xor i32 %lane, 8
  %addr8 = shl i32 %peer8, 2
  %shuffled8 = call i32 @llvm.mxc.bsm.bpermute(i32 %addr8, i32 %bits8)
  %value8 = bitcast i32 %shuffled8 to float
  %sum8 = fadd float %sum16, %value8
  %bits4 = bitcast float %sum8 to i32
  %peer4 = xor i32 %lane, 4
  %addr4 = shl i32 %peer4, 2
  %shuffled4 = call i32 @llvm.mxc.bsm.bpermute(i32 %addr4, i32 %bits4)
  %value4 = bitcast i32 %shuffled4 to float
  %sum4 = fadd float %sum8, %value4
  %bits2 = bitcast float %sum4 to i32
  %peer2 = xor i32 %lane, 2
  %addr2 = shl i32 %peer2, 2
  %shuffled2 = call i32 @llvm.mxc.bsm.bpermute(i32 %addr2, i32 %bits2)
  %value2 = bitcast i32 %shuffled2 to float
  %sum2 = fadd float %sum4, %value2
  %bits1 = bitcast float %sum2 to i32
  %peer1 = xor i32 %lane, 1
  %addr1 = shl i32 %peer1, 2
  %shuffled1 = call i32 @llvm.mxc.bsm.bpermute(i32 %addr1, i32 %bits1)
  %value1 = bitcast i32 %shuffled1 to float
  %sum1 = fadd float %sum2, %value1
  ret float %sum1
}

; Function Attrs: convergent nounwind willreturn memory(none)
declare i32 @llvm.mxc.bsm.bpermute(i32, i32) #3

; Function Attrs: alwaysinline nounwind memory(none)
define i32 @flagmega_sdot4(i32 %a, i32 %b) #0 {
  %a0 = call i32 @llvm.mxc.sbfe.i32(i32 %a, i32 0, i32 8)
  %b0 = call i32 @llvm.mxc.sbfe.i32(i32 %b, i32 0, i32 8)
  %p0 = mul nsw i32 %a0, %b0
  %x0 = add nsw i32 0, %p0
  %a1 = call i32 @llvm.mxc.sbfe.i32(i32 %a, i32 8, i32 8)
  %b1 = call i32 @llvm.mxc.sbfe.i32(i32 %b, i32 8, i32 8)
  %p1 = mul nsw i32 %a1, %b1
  %x1 = add nsw i32 %x0, %p1
  %a2 = call i32 @llvm.mxc.sbfe.i32(i32 %a, i32 16, i32 8)
  %b2 = call i32 @llvm.mxc.sbfe.i32(i32 %b, i32 16, i32 8)
  %p2 = mul nsw i32 %a2, %b2
  %x2 = add nsw i32 %x1, %p2
  %a3 = call i32 @llvm.mxc.sbfe.i32(i32 %a, i32 24, i32 8)
  %b3 = call i32 @llvm.mxc.sbfe.i32(i32 %b, i32 24, i32 8)
  %p3 = mul nsw i32 %a3, %b3
  %x3 = add nsw i32 %x2, %p3
  ret i32 %x3
}

; Function Attrs: nounwind speculatable willreturn memory(none)
declare i32 @llvm.mxc.sbfe.i32(i32, i32, i32) #1

; Function Attrs: alwaysinline convergent nounwind
define i32 @flagmega_bperm(i32 %src_lane, i32 %val) #4 {
  %addr = shl i32 %src_lane, 2
  %res = call i32 @llvm.mxc.bsm.bpermute(i32 %addr, i32 %val)
  ret i32 %res
}

; Function Attrs: alwaysinline nounwind memory(none)
define float @flagmega_hc_div_rn(float %a, float %b) #0 {
  %r = fdiv float %a, %b
  ret float %r
}

; Function Attrs: alwaysinline nounwind memory(none)
define float @flagmega_hc_floor(float %a) #0 {
  %r = call float @llvm.floor.f32(float %a)
  ret float %r
}

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.floor.f32(float) #5

; Function Attrs: alwaysinline nounwind
define i32 @flagmega_qsa_copy8(i64 %src, i64 %dst) #6 {
  %source = inttoptr i64 %src to ptr addrspace(1)
  %target = inttoptr i64 %dst to ptr addrspace(1)
  %x = load <8 x float>, ptr addrspace(1) %source, align 32
  %y = fptrunc <8 x float> %x to <8 x half>
  store <8 x half> %y, ptr addrspace(1) %target, align 16
  ret i32 0
}

attributes #0 = { alwaysinline nounwind memory(none) }
attributes #1 = { nounwind speculatable willreturn memory(none) }
attributes #2 = { alwaysinline convergent nounwind memory(none) }
attributes #3 = { convergent nounwind willreturn memory(none) }
attributes #4 = { alwaysinline convergent nounwind }
attributes #5 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #6 = { alwaysinline nounwind }
