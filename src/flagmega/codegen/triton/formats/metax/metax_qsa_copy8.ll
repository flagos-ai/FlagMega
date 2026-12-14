target triple = "mxc-metax-macahca"
; Eight adjacent projected FP32 V values, rounded to the same FP16 cache format.
; Callers only pass 32B-aligned source and 16B-aligned destination chunks.
define i32 @flagmega_qsa_copy8(i64 %src, i64 %dst) alwaysinline nounwind {
  %source = inttoptr i64 %src to ptr addrspace(1)
  %target = inttoptr i64 %dst to ptr addrspace(1)
  %x = load <8 x float>, ptr addrspace(1) %source, align 32
  %y = fptrunc <8 x float> %x to <8 x half>
  store <8 x half> %y, ptr addrspace(1) %target, align 16
  ret i32 0
}
