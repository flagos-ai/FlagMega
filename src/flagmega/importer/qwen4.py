# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 text trunk as FlagMega SSA. No runtime scheduling or device imports."""
from flagmega.errors import ImporterError
from flagmega.importer.qwen4_checkpoint import Qwen4GGUFCheckpoint
from flagmega.ir import F, Module, verify_module
from flagmega.ir.metax_ticket_layout import BANK_WORDS
from flagmega.ir.model import RefType, TupleType, effect, tensor_type
from flagmega.ir.ops.nn.quantized import ggml_decode as G


class Qwen4ModelImporter:
    def __init__(self, checkpoint, *, revision=None, context=512, mtp_steps=0, mtp_phase=None, fuse_hc_norm_prepare=False,
                 qwen4_grouped_moe=False, qwen4_fuse_hc_b1=False, qwen4_fuse_hc_b2=False,
                 qwen4_fuse_router_gemv=False, qwen4_split_hc_q8k=False, qwen4_keep_gdn_hc_q8k_fused=False, qwen4_split_gdn_hc_q8k_layers=None, qwen4_dual_gdn_tickets=False):
        if not isinstance(checkpoint, Qwen4GGUFCheckpoint):
            raise ImporterError('Qwen4 requires the verified original split GGUF checkpoint provider')
        if type(context) is not int or context < 256 or context > 8192 or context % 256:
            raise ImporterError('Qwen4 compiled context must be 256..8192, page aligned')
        if type(mtp_steps) is not int or not 0 <= mtp_steps <= 4:
            raise ImporterError('Qwen4 MTP draft depth must be between 0 and 4.')
        if (mtp_phase not in (None, 'draft', 'catchup', 'target', 'round')
                or mtp_phase is None and mtp_steps != 0 or mtp_phase in ('draft', 'catchup', 'round') and mtp_steps == 0):
            raise ImporterError('Qwen4 MTP depth requires an explicit draft, catchup, target, or round phase.')
        if mtp_phase is not None and not checkpoint.include_mtp:
            raise ImporterError('Qwen4 MTP requires the complete validated checkpoint inventory.')
        self.checkpoint, self.revision, self.context = checkpoint, revision, context
        self.mtp_steps, self.mtp_phase = mtp_steps, mtp_phase
        if type(fuse_hc_norm_prepare) is not bool or (fuse_hc_norm_prepare and mtp_phase is None):
            raise ImporterError('HC norm preparation fusion requires an explicit MTP phase.')
        self.fuse_hc_norm_prepare = fuse_hc_norm_prepare
        self.grouped_moe = qwen4_grouped_moe
        self.fuse_hc_b1 = qwen4_fuse_hc_b1
        self.fuse_hc_b2 = qwen4_fuse_hc_b2
        if type(qwen4_fuse_router_gemv) is not bool or (qwen4_fuse_router_gemv and (
                revision != 'compact-decode' or mtp_phase not in ('target', 'round') or not qwen4_grouped_moe)):
            raise ImporterError('Fused router GEMV requires compact-decode target/round grouped MoE.')
        self.fuse_router_gemv = qwen4_fuse_router_gemv
        if type(qwen4_split_hc_q8k) is not bool or qwen4_split_hc_q8k and (
                revision != 'compact-decode' or not (qwen4_fuse_hc_b1 and qwen4_fuse_hc_b2)):
            raise ImporterError('Separate HC Q8_K preparation requires compact-decode HC B1+B2.')
        self.split_hc_q8k = qwen4_split_hc_q8k
        if type(qwen4_keep_gdn_hc_q8k_fused) is not bool or qwen4_keep_gdn_hc_q8k_fused and not qwen4_split_hc_q8k:
            raise ImporterError('Selective GDN HC fusion requires the split HC recipe.')
        self.keep_gdn_hc_q8k_fused = qwen4_keep_gdn_hc_q8k_fused
        if qwen4_split_gdn_hc_q8k_layers is not None and (
                type(qwen4_split_gdn_hc_q8k_layers) is not int or not 0 <= qwen4_split_gdn_hc_q8k_layers <= 30
                or not qwen4_split_hc_q8k or qwen4_keep_gdn_hc_q8k_fused):
            raise ImporterError('Partial GDN HC splitting requires 0–30 layers, split HC, and no forced GDN fusion.')
        self.split_gdn_hc_q8k_layers = qwen4_split_gdn_hc_q8k_layers
        self.dual_gdn_tickets = qwen4_dual_gdn_tickets and mtp_phase == "round" and mtp_steps == 2

    def import_module(self):
        checkpoint = self.checkpoint
        capacity, page = self.context, 256
        meta = checkpoint.metadata
        h, head, hidden, hc = 16, 256, 2048, 4
        experts, routes, qlayers, glayers = 256, 8, 10, 30
        eps, rope, theta = 1e-6, 64, 1e7
        vocab = 248320

        def ref(name, **fields):
            return RefType(name, tuple((k, tensor_type(dtype, shape)) for k, (dtype, shape) in fields.items()))

        class Graph(Module):
            def scalar(self, x):
                return F.builtin.scalar_const(tensor_type('float32', ()), x)

            def reshape(self, x, *shape):
                return F.tensors.reshape(x, shape)

            def elementwise(self, op, a, b):
                from itertools import zip_longest
                x = tuple(d.fixed_value for d in a.type.shape)
                y = tuple(d.fixed_value for d in b.type.shape)
                out = []
                for r,s in zip_longest(reversed(x),reversed(y),fillvalue=1):
                    if r != s and 1 not in (r,s):
                        raise ImporterError(f'Invalid broadcast operands: {x}, {y}')
                    out.append(max(r,s))
                out = tuple(reversed(out))
                if x != out:
                    a = (F.builtin.splat_const(tensor_type(a.type.dtype,out),a.attrs['value'])
                         if a.op=='builtin.scalar_const' else F.tensors.broadcast_to(a,shape=out))
                if y != out:
                    b = (F.builtin.splat_const(tensor_type(b.type.dtype,out),b.attrs['value'])
                         if b.op=='builtin.scalar_const' else F.tensors.broadcast_to(b,shape=out))
                return op(a,b)

            def add(self, a, b):
                return self.elementwise(F.math.add,a,b)

            def mul(self, a, b):
                return self.elementwise(F.math.mul,a,b)

            def read_weight(self, k):
                info = checkpoint.tensor_info(k)
                if k in self.formals: return self.formals[k]
                if k not in weights:
                    weights[k] = self.weight(k, info.storage_type, source=info.source, key=k,
                                             id='w_' + k.replace('.', '_'))
                return weights[k]

            def proj(self, x, key, ids=None, distinct=False, *, batched=False, prepared=False, expert_table=None):
                view = checkpoint.tensors[key]
                k, n = view.shape[0], view.rows
                enc = view.encoding.name
                w = self.read_weight(key)
                if len(view.shape) == 1:
                    w = self.reshape(w,1,k)
                mode = ('round_bf16' if enc=='BF16' else 'q8_0_f16_scale' if enc=='Q8_0' else
                        'q8_k_signed_max_f32_scale' if enc in ('IQ4_XS','Q4_K','Q5_K','Q6_K') else None)
                if mode and not prepared:
                    if batched and distinct:
                        rows = x.type.shape[0].fixed_value
                        x = self.reshape(G.PrepareGGMLActivation.construct(self.reshape(x, rows * routes, k), mode=mode),
                                         rows, routes, k)
                    else:
                        x = G.PrepareGGMLActivation.construct(x, mode=mode)
                fields = {'encoding': enc, 'k': k, 'n': n}
                if ids is not None:
                    if expert_table is not None:
                        return G.GGMLGroupedMatVecBatch.construct(x, w, ids, expert_table, experts=view.experts,
                                                                 routes=routes, distinct_inputs=distinct, **fields)
                    op = G.GGMLRoutedMatVecBatch if batched else G.GGMLRoutedMatVec
                    return op.construct(x,w,ids,experts=view.experts,routes=routes,distinct_inputs=distinct,**fields)
                op = G.GGMLMatVecBatch if batched else G.GGMLMatVec
                return op.construct(x,w,**fields)

            def select_rows(self, ids, key):
                v = checkpoint.tensors[key]
                return G.GGMLGatherRows.construct(ids,self.read_weight(key),encoding=v.encoding.name,k=v.shape[0],n=v.rows)

            def flat_slice(self, x, a, b):
                return F.tensors.slice(x, starts=(a,), ends=(b,), axes=(0,))

            def rms(self, x, w):
                return G.DecodeGroupedRMS.construct(x,w,epsilon=eps)

            def hc_mix(self, x, prefix, head_only=False):
                a = self.reshape(self.rms(x,self.reshape(self.read_weight(prefix+'norm.weight'),hc,hidden)),hc*hidden)
                y = self.proj(a,prefix+('down.weight' if head_only else 'down_inject.weight'))
                low = F.math.silu(self.mul(self.flat_slice(y,0,256),self.scalar(.25)))
                gate = self.proj(low,prefix+'up.weight')
                gated = self.mul(a,F.math.sigmoid(gate))
                z = self.reshape(gated,hc,hidden)
                # Ordered sum maintains the signed strict FP contract.
                v = [self.reshape(F.tensors.slice(z,starts=(j,),ends=(j+1,),axes=(0,)),hidden) for j in range(hc)]
                acc = v[0]
                for row in v[1:]: acc = self.add(acc,row)
                mixed = self.mul(acc,self.scalar(.25))
                inj = None if head_only else self.mul(
                    F.math.sigmoid(self.mul(self.flat_slice(y,256,260),self.scalar(.25))),self.scalar(2.))
                return mixed,inj

            def stack(self, xs, width):
                return self.reshape(F.tensors.concat(*xs, axis=0), len(xs), width)

            def rows(self, x, count, width):
                flat = self.reshape(x, count * width)
                return tuple(self.flat_slice(flat, i * width, (i + 1) * width) for i in range(count))

            def hc_mix_batch(self, residual, prefix, *, head_only=False, inject_required=True, modes=('none',), pending=None, return_residual=False,
                             split_gdn_hc=None, hc_tickets=None):
                gamma = self.reshape(self.read_weight(prefix + 'norm.weight'), hc, hidden)
                key = prefix + ('down.weight' if head_only else 'down_inject.weight')
                if pending is not None:
                    mode = ('q8_0_f16_scale' if checkpoint.tensors[key].encoding.name == 'Q8_0'
                            else 'q8_k_signed_max_f32_scale')
                    op = G.DecodeHCMoENormPrepareBatch if len(pending) == 5 else G.DecodeHCAddNormPrepareBatch
                    norm, prepared, residual = F.tensors.get_items(op.construct(
                        residual, gamma, *pending, epsilon=eps, mode=mode), 0, 1, 2)
                    down = self.proj(prepared, key, batched=True, prepared=True)
                elif self_owner.fuse_hc_norm_prepare:
                    mode = ('q8_0_f16_scale' if checkpoint.tensors[key].encoding.name == 'Q8_0'
                            else 'q8_k_signed_max_f32_scale')
                    norm, prepared = F.tensors.get_items(
                        G.DecodeHCNormPrepareBatch.construct(residual, gamma, epsilon=eps, mode=mode), 0, 1)
                    down = self.proj(prepared, key, batched=True, prepared=True)
                else:
                    rows = residual.type.shape[0].fixed_value
                    gamma = self.reshape(gamma, 1, hc, hidden)
                    gamma = self.reshape(F.tensors.broadcast_to(gamma, shape=(rows, hc, hidden)), rows * hc, hidden)
                    norm = self.rms(self.reshape(residual, rows * hc, hidden), gamma)
                    norm = self.reshape(norm, rows, hc, hidden)
                    prepared = self.reshape(norm, rows, hc * hidden)
                    down = self.proj(prepared, key, batched=True)
                up_key = prefix + 'up.weight'
                up_mode = 'q8_0_f16_scale' if checkpoint.tensors[up_key].encoding.name == 'Q8_0' else 'q8_k_signed_max_f32_scale'
                up_encoding = checkpoint.tensors[up_key].encoding.name
                if (self_owner.fuse_hc_b2 and self_owner.revision == 'compact-decode'
                        and self_owner.fuse_hc_b1 and up_encoding in ('Q5_K', 'Q6_K')):
                    emit_inject = inject_required and not head_only
                    kquant = 'q8_k_signed_max_f32_scale'
                    split = self_owner.split_hc_q8k and kquant in modes and not (
                        self_owner.keep_gdn_hc_q8k_fused and not head_only
                        and 'none' not in modes and 'q8_0_f16_scale' in modes)
                    if split_gdn_hc is not None:
                        split = split_gdn_hc and kquant in modes
                    if hc_tickets is not None:
                        split = False
                        modes = ('none', *modes)
                    collapse_modes = tuple(dict.fromkeys('none' if split and mode == kquant else mode for mode in modes))
                    result = G.DecodeHCLowUpCollapsePrepareBatch.construct(
                        down, self.read_weight(up_key), norm, *((hc_tickets,) if hc_tickets is not None else ()),
                         encoding=up_encoding, k=256, n=hc * hidden,
                        modes=collapse_modes, streams=0 if head_only else hc, emit_inject=emit_inject)
                    variants = ((result,) if len(collapse_modes) == 1 and not emit_inject else
                                F.tensors.get_items(result, *range(len(collapse_modes))))
                    inject = F.tensors.get_item(result, len(collapse_modes)) if emit_inject else None
                    prepared = dict(zip(collapse_modes, variants, strict=True))
                    if split:
                        prepared[kquant] = G.PrepareGGMLActivation.construct(prepared['none'], mode=kquant)
                    outputs = (prepared, inject)
                    return (*outputs, residual) if return_residual else outputs
                low_prep = G.DecodeHCLowPrepareBatch.construct(down, rank=256, streams=0 if head_only else hc, mode=up_mode)
                low, inject = (low_prep, None) if head_only else F.tensors.get_items(low_prep, 0, 1)
                if (self_owner.fuse_hc_b2 and up_encoding in ('Q5_K', 'Q6_K')
                        and (self_owner.revision == 'compact-decode' or 'q8_k_signed_max_f32_scale' not in modes)):
                    collapsed = G.DecodeHCUpCollapsePrepareBatch.construct(low, self.read_weight(up_key), norm,
                        encoding=up_encoding, k=256, n=hc * hidden, modes=modes)
                else:
                    gate = self.proj(low, up_key, batched=True, prepared=True)
                    collapsed = G.DecodeHCCollapsePrepareBatch.construct(norm, gate, modes=modes)
                variants = (collapsed,) if len(modes) == 1 else F.tensors.get_items(collapsed, *range(len(modes)))
                mixed = dict(zip(modes, variants, strict=True))
                result = (mixed, inject if inject_required else None)
                return (*result, residual) if return_residual else result

            def add_hc_batch(self, residual, updates, inject):
                return G.DecodeHCAddBatch.construct(residual, updates, inject)

            def add_hc(self, x, v, inj):
                return self.add(x,self.mul(self.reshape(v,1,hidden),self.reshape(inj,hc,1)))

            def ple(self, x, token, hist, pos, ple_state, slot=None, **ring):
                def a(key): return meta['qwen4exp.ple.'+key]
                hash_op = G.DecodeNgramHash if slot is None else G.DecodeNgramHashRing
                slot_arg = () if slot is None else (slot,)
                ids = hash_op.construct(token,hist,*slot_arg,pad=a('eos_token_id'),head_sizes=a('head_vocab_sizes'),
                        head_offsets=a('head_offsets'),multipliers=a('layer_multipliers'), **ring)
                enc = self.reshape(self.select_rows(ids,'per_layer_token_embd.weight'),2048)
                k = self.reshape(self.proj(enc,'blk.1.ple_key.weight'),hc,hidden)
                v = self.proj(enc,'blk.1.ple_value.weight')
                return self.ple_apply(x, k, v, pos, ple_state, slot, **ring)

            def ple_apply(self, x, k, v, pos, ple_state, slot, **ring):
                slot_arg = () if slot is None else (slot,)
                qn = self.rms(x,self.reshape(self.read_weight('blk.1.ple_norm_query.weight'),hc,hidden))
                kn = self.rms(k,self.reshape(self.read_weight('blk.1.ple_norm_key.weight'),hc,hidden))
                gate = G.DecodePLEGate.construct(qn,kn)
                gated = self.mul(self.reshape(gate,hc,1),self.reshape(v,1,hidden))
                gn = self.reshape(self.rms(gated,self.reshape(self.read_weight('blk.1.ple_norm_conv.weight'),hc,hidden)),8192)
                conv_op = G.DecodeDilatedConv if slot is None else G.DecodeDilatedConvRing
                result = conv_op.construct(gn,self.read_weight('blk.1.ple_conv1d.weight'),pos,ple_state,*slot_arg,
                                           dilation=3,**ring)
                delta, next_state = F.tensors.get_items(result,0,1)
                return self.add(x,self.add(gated,self.reshape(delta,hc,hidden))), next_state

            def gdn(self, x, prefix, i, conv, matrix, slot=None, **ring):
                qkvz = self.proj(x, prefix + 'attn_qkv_gate.weight')
                ba = self.proj(x, prefix + 'ssm_beta_alpha.weight')
                out, conv, matrix = self.gdn_step(qkvz, ba, prefix, i, conv, matrix, slot, **ring)
                return self.proj(out, prefix + 'ssm_out.weight'), conv, matrix

            def gdn_step(self, qkvz, ba, prefix, i, conv, matrix, slot=None, **ring):
                shift_op = G.DecodeShiftConv if slot is None else G.DecodeShiftConvRing
                delta_op = G.DecodeDeltaRecurrence if slot is None else G.DecodeDeltaRecurrenceRing
                slot_arg = () if slot is None else (slot,)
                cv = shift_op.construct(qkvz, self.read_weight(prefix + 'ssm_conv1d.weight'), conv, i, *slot_arg,
                                        layers=glayers, width=8192, taps=4, **ring)
                c, next_conv = F.tensors.get_items(cv, 0, 1)
                qk = self.reshape(self.flat_slice(c, 0, 4096), 32, 128)
                qk = G.DecodeGDNNormalize.construct(qk, epsilon=eps)
                rec = delta_op.construct(self.reshape(qk, 4096), c, ba, self.read_weight(prefix + 'ssm_a'),
                         self.read_weight(prefix + 'ssm_dt.bias'), matrix, i, *slot_arg,
                         layers=glayers, heads_qk=16, heads_v=32, width=128, **ring)
                core, next_mat = F.tensors.get_items(rec, 0, 1)
                norm = self.rms(self.reshape(core, 32, 128), self.read_weight(prefix + 'ssm_norm.weight'))
                out = self.mul(self.reshape(norm, 4096), F.math.sigmoid(self.flat_slice(qkvz, 8192, 12288)))
                return out, next_conv, next_mat

            def qsa(self, x, prefix, i, pos, pages, index, cache, *, layers=qlayers):
                weights = ('indexer.k_proj.weight', 'indexer.q_proj.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight')
                inputs = [self.proj(x, prefix + weight) for weight in weights]
                out, index, cache = self.qsa_step(*inputs, prefix, i, pos, pages, index, cache, layers=layers)
                return self.proj(out, prefix + 'attn_output.weight'), index, cache

            def qsa_step(self, idx, iq, qg, key, val, prefix, i, pos, pages, index, cache, *, layers=qlayers):
                ir = self.rms(self.reshape(iq, 4, 128), self.read_weight(prefix + 'indexer.q_norm.weight'))
                ir = G.DecodePositionRoPE.construct(ir, pos, rotary=rope, theta=theta)
                conf = dict(layers=layers, page_size=page, pool_size=4)
                index = G.DecodePooledIndexWrite.construct(idx, self.read_weight(prefix + 'indexer.k_norm.weight'), pos,
                                                          pages, index, i, rotary=rope, theta=theta, **conf)
                score = G.DecodePooledIndexScore.construct(ir, pos, pages, index, i, **conf)
                keep = G.DecodePoolSelection.construct(score, pos, pool_size=4, budget_pools=512)
                qg = self.reshape(qg, h, 2, head)
                query, gate = [self.reshape(F.tensors.slice(qg, starts=(j,), ends=(j + 1,), axes=(1,)), h, head)
                               for j in (0, 1)]
                key, val = self.reshape(key, 2, head), self.reshape(val, 2, head)
                query, key = [G.DecodePositionRoPE.construct(self.rms(y, self.read_weight(prefix + f'attn_{part}_norm.weight')),
                              pos, rotary=rope, theta=theta) for y, part in ((query, 'q'), (key, 'k'))]
                cache = G.DecodePagedKVWrite.construct(key, val, pos, pages, cache, i, layers=layers, page_size=page)
                out = G.DecodeSparsePagedAttention.construct(query, keep, pos, pages, cache, i, kv_heads=2, **conf)
                return self.reshape(self.mul(out, F.math.sigmoid(gate)), h * head), index, cache

            def moe(self, x, prefix):
                router = self.proj(x,prefix+'ffn_gate_inp.weight')
                ids,prob = F.tensors.get_items(G.DecodeRouter.construct(router,routes=routes),0,1)
                gate,up = [self.proj(x,prefix+f'ffn_{k}_exps.weight',ids) for k in ('gate','up')]
                down = self.proj(self.mul(F.math.silu(gate),up),prefix+'ffn_down_exps.weight',ids,distinct=True)
                gs,us = [self.proj(x,prefix+f'ffn_{k}_shexp.weight') for k in ('gate','up')]
                shared = self.proj(self.mul(F.math.silu(gs),us),prefix+'ffn_down_shexp.weight')
                sw = self.proj(x,prefix+'ffn_gate_inp_shexp.weight')
                return self.add(G.DecodeRouteWeightedSum.construct(down,prob),self.mul(shared,F.math.sigmoid(sw)))

            def batched_moe(self, x, prefix, *, defer=False):
                route_key = prefix + 'ffn_gate_inp.weight'
                shared_mode = 'q8_k_signed_max_f32_scale' if prefix == 'blk.40.' else 'q8_0_f16_scale'
                eager_shared = self_owner.revision == 'compact-decode' and self_owner.fuse_hc_b1
                if eager_shared:
                    gs, us = [self.proj(x[shared_mode], prefix + f'ffn_{k}_shexp.weight', batched=True, prepared=True)
                              for k in ('gate', 'up')]
                    shared_gate = self.proj(x['none'], prefix + 'ffn_gate_inp_shexp.weight', batched=True)
                else:
                    gs = us = shared_gate = None
                grouped = self_owner.grouped_moe and prefix != 'blk.40.'
                if self_owner.fuse_router_gemv and grouped:
                    routing = G.DecodeRouterGemvTopKBatch.construct(x['none'], self.read_weight(route_key),
                                                                  routes=routes, emit_expert_table=True)
                else:
                    route_logits = self.proj(x['none'], route_key, batched=True)
                    routing = G.DecodeRouterBatch.construct(route_logits, routes=routes, emit_expert_table=grouped)
                ids, probabilities = F.tensors.get_items(routing, 0, 1)
                table = F.tensors.get_item(routing, 2) if grouped else None
                glu = G.DecodeSwiGLUPrepareBatch.construct(gs, us, mode=shared_mode) if eager_shared else None
                gate, up = [self.proj(x['q8_k_signed_max_f32_scale'], prefix + f'ffn_{k}_exps.weight', ids,
                                      batched=True, prepared=True, expert_table=table) for k in ('gate', 'up')]
                routed_glu = G.DecodeSwiGLUPrepareBatch.construct(gate, up, mode='q8_k_signed_max_f32_scale')
                shared = self.proj(glu, prefix + 'ffn_down_shexp.weight', batched=True, prepared=True) if eager_shared else None
                down = self.proj(routed_glu, prefix + 'ffn_down_exps.weight', ids, distinct=True, batched=True, prepared=True, expert_table=table)
                if not eager_shared:
                    gs, us = [self.proj(x[shared_mode], prefix + f'ffn_{k}_shexp.weight', batched=True, prepared=True)
                              for k in ('gate', 'up')]
                    glu = G.DecodeSwiGLUPrepareBatch.construct(gs, us, mode=shared_mode)
                    shared = self.proj(glu, prefix + 'ffn_down_shexp.weight', batched=True, prepared=True)
                    shared_gate = self.proj(x['none'], prefix + 'ffn_gate_inp_shexp.weight', batched=True)
                fused = (down, probabilities, shared, shared_gate)
                return fused if defer else G.DecodeMoECombineBatch.construct(*fused)

            def verifier_ffn(self, residual, pending=None):
                name, prefix = 'verify_ffn_batch', 'blk.0.'
                param = self.input('residual', residual.type, id=f'{name}_residual', metadata={'function_parameter': name})
                pending_params = tuple(self.input(key, value.type, id=f'{name}_incoming_{key}',
                    metadata={'function_parameter': name}) for key, value in zip(('update','inject'), pending or ()))
                keys = tuple(k[len(prefix):] for k in checkpoint.keys if k.startswith(prefix)
                             and k[len(prefix):].startswith(('ffn_', 'hc_ffn_')))
                self.formals = {prefix + key: self.input(key, checkpoint.tensor_info(prefix + key).storage_type,
                                id=f'{name}_{key.replace(".", "_")}', metadata={'function_parameter': name}) for key in keys}
                mixed, inject, after = self.hc_mix_batch(param, prefix + 'hc_ffn_',
                    modes=('none', 'q8_0_f16_scale', 'q8_k_signed_max_f32_scale'),
                    pending=pending_params or None, return_residual=True)
                deferred = bool(pending_params) and self_owner.fuse_hc_b2
                updates = self.batched_moe(mixed, prefix, defer=deferred)
                outputs = ((after, *updates, inject) if deferred else (after, updates, inject)) if pending_params else (self.add_hc_batch(after, updates, inject),)
                self.function(name, (param, *pending_params, *self.formals.values()), outputs,
                              attrs={'calling_convention': 'device', 'noinline': True, 'reusable': True})
                self.formals = {}
                return name, keys

            def qsa_batch(self, mixed, prefix, pos, pages, a, b, layer, *, layers):
                activation = 'q8_k_signed_max_f32_scale' if prefix == 'blk.40.' else 'q8_0_f16_scale'
                all_visible = self_owner.revision == 'compact-decode' and self_owner.fuse_hc_b1 and capacity // 4 <= 512
                weights = ('attn_q.weight', 'attn_k.weight', 'attn_v.weight')
                raw = self.proj(mixed['round_bf16'], prefix + 'indexer.k_proj.weight', batched=True, prepared=True)
                if not all_visible:
                    iq = self.proj(mixed['round_bf16'], prefix + 'indexer.q_proj.weight', batched=True, prepared=True)
                qg, key, val = [self.proj(mixed[activation], prefix + name, batched=True, prepared=True) for name in weights]
                if all_visible:
                    # No pool scoring or index-query consumer can run when
                    # all completed pools fit the fixed budget. The existing
                    # cache-writer ABI still needs a typed scratch query port;
                    # the matching-width key has no effect on index/KV writes.
                    self.read_weight(prefix + 'indexer.q_proj.weight')  # retain the checkpoint inventory
                    iq = key
                gamma = tuple(self.read_weight(prefix + name) for name in ('indexer.k_norm.weight', 'indexer.q_norm.weight',
                                                                           'attn_q_norm.weight', 'attn_k_norm.weight'))
                conf = dict(layers=layers, page_size=page, pool_size=4)
                packed = G.DecodeQSAQKVRopeKVBatch.construct(raw, iq, qg, key, val, *gamma, pos, pages, a, b, layer,
                                                              rotary=rope, theta=theta, epsilon=eps, **conf)
                iq, query, a, b = F.tensors.get_items(packed, 0, 1, 2, 3)
                if all_visible:
                    keep = pos  # typed sentinel: all complete visible pools fit the fixed budget
                elif self_owner.fuse_hc_b1 and capacity // 4 <= 512:
                    keep = G.DecodeQSAAllVisiblePools.construct(pos, pools=capacity // 4, pool_size=4, budget_pools=512)
                else:
                    scores = G.DecodeQSAPoolScoreBatch.construct(iq, pos, pages, a, layer, width=128, budget_pools=512, **conf)
                    keep = G.DecodeQSAPoolSelectBatch.construct(scores, pos, pool_size=4, budget_pools=512)
                out_key = prefix + 'attn_output.weight'
                encoding = checkpoint.tensors[out_key].encoding.name
                compact = self_owner.revision == 'compact-decode' and self_owner.fuse_hc_b1
                # blk.40 attn_output is Q5_K (trunk QSA uses Q8_0). Preserve
                # the consumer's native activation format, not an FP32 round-trip.
                mode = {'Q8_0': 'q8_0_f16_scale', 'Q5_K': 'q8_k_signed_max_f32_scale'}.get(encoding, 'none') if compact else 'none'
                y = G.DecodeQSASparseAttendGateBatch.construct(query, qg, keep, pos, pages, b, layer, kv_heads=2,
                                                                width=head, compact_mode=mode, all_visible=all_visible, **conf)
                if mode == 'none':
                    updates = self.proj(y, out_key, batched=True)
                else:
                    updates = G.GGMLMatVecBatch.construct(y, self.read_weight(out_key), encoding=encoding,
                        k=h * head, n=hidden, packed_activation=mode)
                return updates, a, b

            def verifier_attention(self, kind, residual, positions, pages, state_a, state_b, layer, slot, slots,
                                   pending=None, split_gdn_hc=None, hc_tickets=None):
                specialization = '_with_moe' if pending and len(pending) == 5 else '_with_residual' if pending else ''
                name = f'verify_{kind}_batch' + specialization + ('_dual_hc' if hc_tickets is not None else '_split_hc' if split_gdn_hc is True else '')
                is_qsa = kind == 'qsa'
                prefix = 'blk.3.' if is_qsa else 'blk.0.'
                params = []

                def param(key, type_):
                    value = self.input(key, type_, id=f'{name}_{key.replace(".", "_")}', metadata={'function_parameter': name})
                    params.append(value)
                    return value

                x = param('residual', residual.type)
                pending_params = tuple(param(f'incoming_{i}', value.type) for i, value in enumerate(pending or ()))
                pos = param('positions', tensor_type('int32', (len(positions),))) if is_qsa else None
                pages = param('pages', pages.type) if is_qsa else None
                a, b = param('state_a', state_a.type), param('state_b', state_b.type)
                layer = param('layer', layer.type)
                slot = param('committed_slot', slot.type) if not is_qsa else None
                if hc_tickets is not None:
                    hc_tickets = param('hc_tickets', hc_tickets.type)
                keys = tuple(key.removeprefix(prefix) for key in checkpoint.keys if key.startswith(prefix)
                             and not key.removeprefix(prefix).startswith(('ffn_', 'hc_ffn_')))
                self.formals = {prefix + key: param(key, checkpoint.tensor_info(prefix + key).storage_type) for key in keys}
                modes = ('round_bf16', 'q8_0_f16_scale') if is_qsa else ('q8_k_signed_max_f32_scale', 'q8_0_f16_scale')
                mixed, inject, x = self.hc_mix_batch(x, prefix + 'hc_attn_', modes=modes,
                    pending=pending_params or None, return_residual=True, split_gdn_hc=split_gdn_hc, hc_tickets=hc_tickets)
                if is_qsa:
                    updates, a, b = self.qsa_batch(mixed, prefix, pos, pages, a, b, layer, layers=qlayers)
                else:
                    qkvz = self.proj(mixed[modes[0]], prefix + 'attn_qkv_gate.weight', batched=True, prepared=True)
                    ba = self.proj(mixed[modes[1]], prefix + 'ssm_beta_alpha.weight', batched=True, prepared=True)
                    if self_owner.fuse_hc_b1:
                        shift = G.DecodeShiftConvNormRingBatch.construct(qkvz, self.read_weight(prefix + 'ssm_conv1d.weight'),
                            a, layer, slot, layers=glayers, width=8192, taps=4, slots=slots, heads=32, head_width=128, epsilon=eps)
                        conv, norm, a = F.tensors.get_items(shift, 0, 1, 2)
                    else:
                        shift = G.DecodeShiftConvRingBatch.construct(
                            qkvz, self.read_weight(prefix + 'ssm_conv1d.weight'), a, layer, slot,
                            layers=glayers, width=8192, taps=4, slots=slots)
                        conv, a = F.tensors.get_items(shift, 0, 1)
                        norm = G.DecodeGDNNormalizeBatch.construct(conv, epsilon=eps, width=128, heads=32)
                    recurrence = G.DecodeDeltaRecurrenceRingBatch.construct(
                        norm, conv, ba, self.read_weight(prefix + 'ssm_a'),
                        self.read_weight(prefix + 'ssm_dt.bias'), b, layer, slot,
                        layers=glayers, heads_qk=16, heads_v=32, width=128, slots=slots)
                    core, b = F.tensors.get_items(recurrence, 0, 1)
                    gated = G.DecodeGDNGatedRMSPrepareBatch.construct(core, self.read_weight(prefix + 'ssm_norm.weight'),
                                                                      qkvz, heads=32, epsilon=eps, gate_offset=8192,
                                                                      mode='q8_0_f16_scale')
                    updates = self.proj(gated, prefix + 'ssm_out.weight', batched=True, prepared=True)
                outputs = (x, a, b, updates, inject) if self_owner.fuse_hc_b1 else (self.add_hc_batch(x, updates, inject), a, b)
                self.function(name, params, outputs,
                              attrs={'calling_convention': 'device', 'noinline': True, 'reusable': True})
                self.formals = {}
                return name, keys

            def decoder(self, kind, x, pos, pages, st_a, st_b, layer, slot=None, *, attention_only=False, **ring):
                name = f'decode_{kind}' if slot is None else f'decode_{kind}_row_{ring["row"]}'
                if attention_only:
                    name += '_attn'
                sig = []
                def param(key, typ):
                    n = self.input(key, typ, id=f'{name}_{key.replace(".","_")}', metadata={'function_parameter':name})
                    sig.append(n)
                    return n
                a = param('residual',x.type)
                p = param('position',pos.type) if kind=='qsa' else None
                pt = param('pages',pages.type) if kind=='qsa' else None
                ca, cb = param('state_a',st_a.type),param('state_b',st_b.type)
                si = param('layer',layer.type)
                ring_slot = param('committed_slot', slot.type) if slot is not None else None
                source = 'blk.3.' if kind=='qsa' else 'blk.0.'
                keys = tuple(k[len(source):] for k in checkpoint.keys if k.startswith(source)
                             and (not attention_only or not k[len(source):].startswith(('ffn_', 'hc_ffn_'))))
                self.formals = {source+k:param(k,checkpoint.tensor_info(source+k).storage_type) for k in keys}
                attn,inj = self.hc_mix(a,source+'hc_attn_')
                if kind=='qsa':
                    y,ca,cb = self.qsa(attn,source,si,p,pt,ca,cb)
                else:
                    y,ca,cb = self.gdn(attn,source,si,ca,cb,ring_slot,**ring)
                a = self.add_hc(a,y,inj)
                if not attention_only:
                    ffn,inj = self.hc_mix(a,source+'hc_ffn_')
                    a = self.add_hc(a,self.moe(ffn,source),inj)
                self.formals = {}
                self.function(name,sig,(a,ca,cb),attrs={'calling_convention':'device','noinline':True,'reusable':True})
                return name,keys

            def nextn(self, token, previous_hidden, position, pages, index, cache, *, defer_moe=False):
                prefix = 'blk.40.'
                nextn = prefix + 'nextn.'
                h_norm = self.reshape(self.rms(self.reshape(previous_hidden, 1, hc * hidden),
                                               self.read_weight(nextn + 'hnorm.weight')), hc * hidden)
                embedding = self.select_rows(token, 'token_embd.weight')
                e_norm = self.reshape(self.rms(embedding, self.read_weight(nextn + 'enorm.weight')), hidden)
                if self_owner.revision == 'compact-decode' and self_owner.fuse_hc_b1:
                    e_streams = F.tensors.broadcast_to(self.reshape(e_norm, 1, hidden), shape=(hc, hidden))
                    matrix = F.tensors.concat(e_streams, self.reshape(h_norm, hc, hidden), axis=1)
                else:
                    streams = []
                    for stream in range(hc):
                        h_stream = self.flat_slice(h_norm, stream * hidden, (stream + 1) * hidden)
                        streams.append(F.tensors.concat(e_norm, h_stream, axis=0))
                    matrix = self.reshape(F.tensors.concat(*streams, axis=0), hc, 2 * hidden)
                packed = G.PrepareGGMLActivation.construct(matrix, mode='q8_k_signed_max_f32_scale')
                key = nextn + 'eh_proj.weight'
                residual = G.GGMLMatVecBatch.construct(packed, self.read_weight(key),
                                                      encoding=checkpoint.tensors[key].encoding.name, k=2 * hidden, n=hidden)
                layer = F.builtin.scalar_const(tensor_type('int32', ()), 0)
                residual = self.reshape(residual, 1, hc, hidden)
                attn, inject = self.hc_mix_batch(residual, prefix + 'hc_attn_',
                                                 modes=('round_bf16', 'q8_k_signed_max_f32_scale'))
                update, index, cache = self.qsa_batch(attn, prefix, position, pages, index, cache, layer, layers=1)
                if self_owner.revision == 'compact-decode' and self_owner.fuse_hc_b1:
                    ffn, inject, residual = self.hc_mix_batch(
                        residual, prefix + 'hc_ffn_', modes=('none', 'q8_k_signed_max_f32_scale'),
                        pending=(update, inject), return_residual=True)
                else:
                    residual = self.add_hc_batch(residual, update, inject)
                    ffn, inject = self.hc_mix_batch(residual, prefix + 'hc_ffn_', modes=('none', 'q8_k_signed_max_f32_scale'))
                if defer_moe:
                    updates = self.batched_moe(ffn, prefix, defer=True)
                    return residual, (*updates, inject), index, cache
                residual = self.add_hc_batch(residual, self.batched_moe(ffn, prefix), inject)
                return residual, index, cache

            def draft_state(self):
                idx = self.input('draft_index', ref('pooled_index', raw=('float16', (1, capacity, 128)),
                                 pool=('float16', (1, capacity, 128))), id='draft_index')
                kv = self.input('draft_kv', ref('sparse_paged_kv', key=('float16', (1, capacity, 2, head)),
                                value=('float16', (1, capacity, 2, head))), id='draft_kv')
                return idx, kv

            def draft_steps(self, token, previous, position, pages, idx, kv, *, seed=None):
                steps = self_owner.mtp_steps
                outputs = []
                defer_head = self_owner.revision == 'compact-decode' and self_owner.fuse_hc_b1 and self_owner.fuse_hc_b2
                for step in range(steps):
                    step_pos = position if step == 0 else F.math.add(
                        position, F.builtin.splat_const(tensor_type('int32', (1,)), step))
                    mode = 'q8_k_signed_max_f32_scale'
                    if defer_head:
                        residual, pending, idx, kv = self.nextn(token, previous, step_pos, pages, idx, kv, defer_moe=True)
                        mixed, _, residual = self.hc_mix_batch(
                            residual, 'blk.40.nextn.hc_head_', head_only=True, modes=(mode,),
                            pending=pending, return_residual=True)
                    else:
                        residual, idx, kv = self.nextn(token, previous, step_pos, pages, idx, kv)
                        mixed, _ = self.hc_mix_batch(residual, 'blk.40.nextn.hc_head_', head_only=True, modes=(mode,))
                    previous = self.reshape(residual, hc * hidden)
                    logits = self.proj(mixed[mode], 'output.weight', batched=True, prepared=True)
                    token = F.nn.greedy_sample(logits, name=f'draft_token_{step}')
                    outputs.append(token)
                if seed is not None:
                    tokens = F.tensors.concat(seed, *outputs, axis=0, name='verify_tokens')
                else:
                    tokens = F.tensors.concat(*outputs, axis=0, name='draft_tokens') if len(outputs) > 1 else outputs[0]
                return tokens, previous, idx, kv

            def draft(self):
                self.formals = {}
                token = self.input('pending_token', tensor_type('int32', (1,)), id='pending_token')
                previous = self.input('target_hidden', tensor_type('float32', (hc * hidden,)), id='target_hidden')
                position = self.input('position', tensor_type('int32', (1,)), id='position')
                pages = self.input('block_table', tensor_type('int32', (capacity // page,)), id='block_table')
                idx, kv = self.draft_state()
                inputs = token, previous, position, pages, idx, kv
                self.function('main', inputs, self.draft_steps(*inputs))

            def catchup(self):
                width = self_owner.mtp_steps + 1
                self.formals = {}
                tokens = self.input('verify_tokens', tensor_type('int32', (width,)), id='verify_tokens')
                prior = self.input('target_hidden', tensor_type('float32', (hc * hidden,)), id='target_hidden')
                hiddens = self.input('target_hiddens', tensor_type('float32', (width, hc * hidden)), id='target_hiddens')
                positions = self.input('catchup_positions', tensor_type('int32', (width,)), id='catchup_positions')
                pages = self.input('block_table', tensor_type('int32', (capacity // page,)), id='block_table')
                idx, kv = self.draft_state()
                inputs = tokens, prior, hiddens, positions, pages, idx, kv
                self.function('main', inputs, self.catchup_steps(*inputs))

            def catchup_steps(self, tokens, prior, hiddens, positions, pages, idx, kv, *, base_written=False):
                prefix = 'blk.40.'
                nextn = prefix + 'nextn.'
                width = self_owner.mtp_steps + 1
                start = int(base_written)
                rows = width - start
                selected = self.flat_slice(tokens, start, width) if start else tokens
                selected_positions = self.flat_slice(positions, start, width) if start else positions
                old_hiddens = self.flat_slice(self.reshape(hiddens, width * hc * hidden), 0, (width - 1) * hc * hidden)
                if not base_written:
                    old_hiddens = F.tensors.concat(prior, old_hiddens, axis=0)
                h_norm = self.rms(self.reshape(old_hiddens, rows, hc * hidden), self.read_weight(nextn + 'hnorm.weight'))
                e_norm = self.rms(self.select_rows(selected, 'token_embd.weight'), self.read_weight(nextn + 'enorm.weight'))
                e_streams = F.tensors.broadcast_to(self.reshape(e_norm, rows, 1, hidden), shape=(rows, hc, hidden))
                streams = F.tensors.concat(e_streams, self.reshape(h_norm, rows, hc, hidden), axis=2)
                eh = self.proj(self.reshape(streams, rows * hc, 2 * hidden), nextn + 'eh_proj.weight', batched=True)
                fuse = self_owner.revision == 'compact-decode' and self_owner.fuse_hc_b1
                modes = ('round_bf16', 'q8_k_signed_max_f32_scale') if fuse else ('none',)
                attn, _ = self.hc_mix_batch(self.reshape(eh, rows, hc, hidden), prefix + 'hc_attn_',
                                            inject_required=False, modes=modes)
                projections = ('indexer.k_proj.weight', 'attn_k.weight', 'attn_v.weight')
                if self_owner.fuse_hc_b1:
                    raw, key, value = [self.proj(attn[mode], prefix + name, batched=True, prepared=fuse)
                                       for name, mode in zip(projections, (modes[0], modes[-1], modes[-1]), strict=True)]
                    layer = F.builtin.scalar_const(tensor_type('int32', ()), 0)
                    written = G.DecodeQSACacheWriteBatch.construct(raw, key, value,
                        self.read_weight(prefix + 'indexer.k_norm.weight'), self.read_weight(prefix + 'attn_k_norm.weight'),
                        selected_positions, pages, idx, kv, layer, rotary=rope, theta=theta, epsilon=eps,
                        layers=1, page_size=page, pool_size=4)
                    return F.tensors.get_items(written, 0, 1)
                projected = [self.rows(self.proj(attn['none'], prefix + key, batched=True), rows, checkpoint.tensors[prefix + key].rows)
                             for key in projections]
                layer = F.builtin.scalar_const(tensor_type('int32', ()), 0)
                index_gamma = self.read_weight(prefix + 'indexer.k_norm.weight')
                key_gamma = self.read_weight(prefix + 'attn_k_norm.weight')
                for row, (raw, key, value) in enumerate(zip(*projected, strict=True)):
                    pos = self.flat_slice(selected_positions, row, row + 1)
                    idx = G.DecodePooledIndexWrite.construct(raw, index_gamma, pos, pages, idx, layer,
                                                             rotary=rope, theta=theta, layers=1, page_size=page, pool_size=4)
                    key = G.DecodePositionRoPE.construct(self.rms(self.reshape(key, 2, head), key_gamma), pos,
                                                         rotary=rope, theta=theta)
                    kv = G.DecodePagedKVWrite.construct(key, self.reshape(value, 2, head), pos, pages, kv, layer,
                                                       layers=1, page_size=page)
                return idx, kv

            def target(self):
                steps = self_owner.mtp_steps
                width = steps + 1
                slots = width + 1
                self.formals = {}
                is_round = self_owner.mtp_phase == 'round'
                independent = self_owner.mtp_phase == 'target' and steps == 0
                budget = None if independent else self.input('token_budget', tensor_type('int32', (1,)), id='token_budget')
                pages = self.input('block_table', tensor_type('int32', (capacity // page,)), id='block_table')
                control = self.input('control', ref('speculative_control', committed_slot=('int32', (1,)),
                                     position=('int32', (1,))), id='control')
                history = self.input('history', ref('decode_history', tokens=('int32', (slots, 2)),
                                     position=('int32', (1,))), id='history')
                conv = self.input('gdn_conv', ref('shift_conv', convolution=('float32', (slots, glayers, 8192, 3))), id='conv')
                mat = self.input('gdn_matrix', ref('delta_matrix', matrix=('float32', (slots, glayers, 32, 128, 128))), id='matrix')
                ple = self.input('ple_conv', ref('dilated_conv', history=('float32', (slots, 9, 8192))), id='ple')
                idx = self.input('qsa_index', ref('pooled_index', raw=('float16', (qlayers, capacity, 128)),
                                 pool=('float16', (qlayers, capacity, 128))), id='index')
                kv = self.input('qsa_kv', ref('sparse_paged_kv', key=('float16', (qlayers, capacity, 2, head)),
                                value=('float16', (qlayers, capacity, 2, head))), id='kv')
                slot, base = F.tensors.get_items(G.DecodeControlRead.construct(control), 0, 1)
                if is_round:
                    feedback = self.input('feedback', ref('speculative_feedback', token=('int32', (1,)),
                                          hidden=('float32', (hc * hidden,))), id='feedback')
                    override = self.input('token_override', tensor_type('int32', (1,)), id='token_override')
                    pending, prior = F.tensors.get_items(G.DecodeSpeculativeSeed.construct(feedback, override), 0, 1)
                    draft_idx, draft_kv = self.draft_state()
                    draft_inputs = feedback, override, draft_idx, draft_kv
                    if self_owner.revision == 'compact-decode' and self_owner.fuse_hc_b1:
                        tokens, _, draft_idx, draft_kv = self.draft_steps(pending, prior, base, pages, draft_idx, draft_kv, seed=pending)
                    else:
                        draft_tokens, _, draft_idx, draft_kv = self.draft_steps(pending, prior, base, pages, draft_idx, draft_kv)
                        tokens = F.tensors.concat(pending, draft_tokens, axis=0, name='verify_tokens')
                else:
                    tokens = self.input('verify_tokens', tensor_type('int32', (width,)), id='verify_tokens')
                    draft_inputs = (tokens,)
                tickets = (self.input('hc_tickets', tensor_type('int32', (BANK_WORDS,)), id='hc_tickets')
                           if self_owner.dual_gdn_tickets else None)
                inputs = (*draft_inputs, *((budget,) if not independent else ()), pages, control, history, conv, mat, ple, idx, kv,
                          *((tickets,) if tickets is not None else ()))
                token_rows = [self.flat_slice(tokens, row, row + 1) for row in range(width)]
                positions = [base, *(F.math.add(base, F.builtin.splat_const(tensor_type('int32', (1,)), row))
                                     for row in range(1, width))]
                position_vector = base if width == 1 else F.tensors.concat(*positions, axis=0)
                embedding = self.reshape(self.select_rows(tokens, 'token_embd.weight'), width, 1, hidden)
                residual = F.tensors.broadcast_to(embedding, shape=(width, hc, hidden))
                decoders = {}
                pending = None
                ffn_name, ffn_keys = None, None
                if not self_owner.fuse_hc_b1:
                    ffn_name, ffn_keys = self.verifier_ffn(residual)
                update_type = tensor_type('float32', (width, hidden))
                inject_type = tensor_type('float32', (width, hc))
                ffn_update_types = (update_type, inject_type)
                if self_owner.fuse_hc_b2:
                    ffn_update_types = (tensor_type('float32', (width, routes, hidden)), tensor_type('float32', (width, routes)),
                                        update_type, tensor_type('float32', (width, 1)), inject_type)
                gi, qi = 0, 0
                for layer in range(40):
                    prefix = f'blk.{layer}.'
                    qsa = layer % 4 == 3
                    kind = 'qsa' if qsa else 'gdn'
                    li = F.builtin.scalar_const(tensor_type('int32', ()), qi if qsa else gi)
                    if qsa:
                        qi += 1
                    else:
                        gi += 1
                    if layer == 1:
                        if pending is not None:
                            if len(pending) == 5:
                                residual = self.add_hc_batch(residual, G.DecodeMoECombineBatch.construct(*pending[:4]), pending[4])
                            else:
                                residual = self.add_hc_batch(residual, *pending)
                            pending = None
                        updated = []
                        residual_rows = self.rows(residual, width, hc * hidden)
                        if self_owner.revision == 'compact-decode' and self_owner.fuse_hc_b1:
                            # Hashes keep their ordered history dependency; the
                            # two BF16 projections are stateless and may batch.
                            ids = []
                            cfg = {k: meta['qwen4exp.ple.' + v] for k, v in (
                                ('pad', 'eos_token_id'), ('head_sizes', 'head_vocab_sizes'),
                                ('head_offsets', 'head_offsets'), ('multipliers', 'layer_multipliers'))}
                            for row, token in enumerate(token_rows):
                                ids.append(G.DecodeNgramHashRing.construct(token, history, slot, slots=slots, row=row, **cfg))
                                history = G.DecodeHistoryAdvanceRing.construct(token, history, slot, slots=slots, row=row)
                            ngram_ids = ids[0] if width == 1 else F.tensors.concat(*ids, axis=0)
                            gathered = self.select_rows(ngram_ids, 'per_layer_token_embd.weight')
                            enc = G.PrepareGGMLActivation.construct(self.reshape(gathered, width, hidden), mode='round_bf16')
                            keys = self.proj(enc, 'blk.1.ple_key.weight', batched=True, prepared=True)
                            vals = self.proj(enc, 'blk.1.ple_value.weight', batched=True, prepared=True)
                            def rms_streams(value, weight_key):
                                gamma = self.reshape(self.read_weight(weight_key), 1, hc, hidden)
                                gamma = F.tensors.broadcast_to(gamma, shape=(width, hc, hidden))
                                return self.rms(self.reshape(value, width * hc, hidden),
                                                self.reshape(gamma, width * hc, hidden))

                            qn = rms_streams(residual, 'blk.1.ple_norm_query.weight')
                            kn = rms_streams(keys, 'blk.1.ple_norm_key.weight')
                            gates = G.DecodePLEGate.construct(qn, kn)
                            gated = self.mul(self.reshape(gates, width, hc, 1), self.reshape(vals, width, 1, hidden))
                            normalized = rms_streams(gated, 'blk.1.ple_norm_conv.weight')
                            conv_w = self.read_weight('blk.1.ple_conv1d.weight')
                            deltas = []
                            # Keep the speculative ring updates strictly causal.
                            for row, (pos, gn) in enumerate(zip(positions, self.rows(normalized, width, hc * hidden), strict=True)):
                                res = G.DecodeDilatedConvRing.construct(
                                    gn, conv_w, pos, ple, slot, dilation=3, slots=slots, row=row)
                                delta, ple = F.tensors.get_items(res, 0, 1)
                                deltas.append(delta)
                            delta_batch = self.reshape(deltas[0] if width == 1 else F.tensors.concat(*deltas, axis=0),
                                                       width, hc, hidden)
                            residual = self.add(residual, self.add(gated, delta_batch))
                        else:
                            for row, (token, pos, value) in enumerate(zip(token_rows, positions, residual_rows, strict=True)):
                                value, ple = self.ple(self.reshape(value, hc, hidden), token, history, pos, ple, slot,
                                                      slots=slots, row=row)
                                updated.append(value)
                                history = G.DecodeHistoryAdvanceRing.construct(token, history, slot, slots=slots, row=row)
                            residual = self.reshape(updated[0] if width == 1 else F.tensors.concat(*updated, axis=0),
                                                    width, hc, hidden)
                    st_a, st_b = (idx, kv) if qsa else (conv, mat)
                    split_count = self_owner.split_gdn_hc_q8k_layers
                    split_gdn_hc = None if qsa or split_count is None else gi <= split_count
                    dual = tickets if not qsa and (not pending or len(pending or ()) == 5) else None
                    specialization = kind, len(pending or ()), split_gdn_hc, dual is not None
                    if specialization not in decoders:
                        decoders[specialization] = self.verifier_attention(kind, residual, positions, pages,
                            st_a, st_b, li, slot, slots, pending=pending, split_gdn_hc=split_gdn_hc, hc_tickets=dual)
                    name, keys = decoders[specialization]
                    args = (residual, *(pending or ()), *((position_vector, pages) if qsa else ()), st_a, st_b, li,
                            *((slot,) if not qsa else ()), *((dual,) if dual is not None else ()),
                             *(self.read_weight(prefix + key) for key in keys))
                    types = (residual.type, st_a.type, st_b.type) + ((update_type, inject_type) if self_owner.fuse_hc_b1 else ())
                    call = F.builtin.call(*args, callee=name, result_type=TupleType(types),
                                          effect=effect('read_write', f'{kind}_layer_state'), name=f'verify_layer_{layer}_attn',
                                          metadata={'layer_index': layer})
                    residual, st_a, st_b = F.tensors.get_items(call, 0, 1, 2)
                    if qsa:
                        idx, kv = st_a, st_b
                    else:
                        conv, mat = st_a, st_b
                    if self_owner.fuse_hc_b1:
                        attention_update = F.tensors.get_items(call, 3, 4)
                        if ffn_name is None:
                            ffn_name, ffn_keys = self.verifier_ffn(residual, pending=attention_update)
                        ffn = F.builtin.call(residual, *attention_update, *(self.read_weight(prefix + key) for key in ffn_keys),
                                             callee=ffn_name, result_type=TupleType((residual.type, *ffn_update_types)),
                                             name=f'verify_layer_{layer}_ffn', metadata={'layer_index': layer})
                        residual, *pending = F.tensors.get_items(ffn, *range(1 + len(ffn_update_types)))
                    else:
                        residual = F.builtin.call(residual, *(self.read_weight(prefix + key) for key in ffn_keys),
                                                  callee=ffn_name, result_type=residual.type,
                                                  name=f'verify_layer_{layer}_ffn', metadata={'layer_index': layer})
                mixed, _, residual = self.hc_mix_batch(residual, 'output_hc_', head_only=True,
                    modes=('q8_k_signed_max_f32_scale',), pending=pending, return_residual=True)
                hidden_out = F.tensors.reshape(residual, (width, hc * hidden), name='target_hiddens')
                x = mixed['q8_k_signed_max_f32_scale']
                logits = G.GGMLMatVecBatch.construct(x, self.read_weight('output.weight'), encoding='Q6_K', k=hidden, n=vocab)
                target = F.nn.greedy_sample(logits, name='target_tokens')
                if independent:
                    # No draft/acceptance graph. The standalone driver advances
                    # the two host-controlled ring slots after each target row.
                    self.function('main', inputs, (target, hidden_out, history, conv, mat, ple, idx, kv))
                    return
                draft = self.flat_slice(tokens, 1, width)
                emit, count, control = F.tensors.get_items(G.DecodeSpeculativeCommit.construct(draft, target, base,
                                 budget, control, slots=slots, capacity=capacity,
                                 eos=meta['qwen4exp.ple.eos_token_id']), 0, 1, 2)
                outputs = (emit, count, hidden_out, control, history, conv, mat, ple, idx, kv)
                if is_round:
                    updated = G.DecodeSpeculativeFeedback.construct(emit, count, hidden_out, base, feedback)
                    catchup_positions, feedback = F.tensors.get_items(updated, 0, 1)
                    draft_idx, draft_kv = self.catchup_steps(tokens, prior, hidden_out, catchup_positions, pages, draft_idx, draft_kv,
                                                          base_written=True)
                    outputs = (*outputs, feedback, draft_idx, draft_kv)
                self.function('main', inputs, outputs)

            def forward(self):
                if self_owner.mtp_phase in ('target', 'round'):
                    self.target()
                    return
                if self_owner.mtp_phase == 'draft':
                    self.draft()
                    return
                if self_owner.mtp_phase == 'catchup':
                    self.catchup()
                    return
                self.formals = {}
                inp = self.input('input_ids',tensor_type('int32',(1,)),id='input_ids')
                pages = self.input('block_table',tensor_type('int32',(capacity//page,)),id='block_table')
                history = hist = self.input('history',ref('decode_history',tokens=('int32',(2,)),position=('int32',(1,))),id='history')
                old_conv = conv = self.input('gdn_conv',ref('shift_conv',convolution=('float32',(glayers,8192,3))),id='conv')
                old_mat = mat = self.input('gdn_matrix',ref('delta_matrix',matrix=('float32',(glayers,32,128,128))),id='matrix')
                old_ple = ple = self.input('ple_conv',ref('dilated_conv',history=('float32',(9,8192))),id='ple')
                old_idx = idx = self.input('qsa_index',ref('pooled_index',raw=('float16',(qlayers,capacity,128)),
                            pool=('float16',(qlayers,capacity,128))),id='index')
                old_kv = kv = self.input('qsa_kv',ref('sparse_paged_kv',key=('float16',(qlayers,capacity,2,head)),
                            value=('float16',(qlayers,capacity,2,head))),id='kv')
                pos = G.DecodeHistoryPosition.construct(hist)
                state_at = self.select_rows(inp,'token_embd.weight')
                x = F.tensors.broadcast_to(state_at,shape=(hc,hidden))
                gi, qi = 0, 0
                decoders = {}
                for layer in range(40):
                    prefix = f'blk.{layer}.'
                    if layer == 1:
                        x,ple = self.ple(x,inp,hist,pos,ple)
                    qsa = layer % 4 == 3
                    kind = 'qsa' if qsa else 'gdn'
                    st_a,st_b = (idx,kv) if qsa else (conv,mat)
                    si = F.builtin.scalar_const(tensor_type('int32',()), qi if qsa else gi)
                    if kind not in decoders:
                        decoders[kind] = self.decoder(kind,x,pos,pages,st_a,st_b,si)
                    name,keys = decoders[kind]
                    arguments = [x,*((pos,pages) if qsa else ()),st_a,st_b,si]
                    arguments.extend(self.read_weight(prefix+k) for k in keys)
                    call = F.builtin.call(*arguments, callee=name, result_type=TupleType((x.type,st_a.type,st_b.type)),
                              effect=effect('read_write',f'{kind}_layer_state'),name=f'layer_{layer}_call',metadata={'layer_index':layer})
                    x,st_a,st_b = F.tensors.get_items(call,0,1,2)
                    if qsa: idx,kv=st_a,st_b; qi += 1
                    else: conv,mat=st_a,st_b; gi += 1
                y,_ = self.hc_mix(x,'output_hc_',head_only=True)
                logits = self.proj(y,'output.weight')
                sample = F.nn.greedy_sample(self.reshape(logits,1,vocab),name='next_token')
                hist = G.DecodeHistoryAdvance.construct(inp,hist)
                self.function('main',(inp,pages,history,old_conv,old_mat,old_ple,old_idx,old_kv),
                              (logits,sample,hist,conv,mat,ple,idx,kv))

        self_owner = self
        weights = {}
        graph = Graph(dialect='high_level',stage='imported',entry='main', metadata={
            'architecture':'Qwen4ForCausalLM', 'model_type':'qwen4_native_gguf', 'scope':'text-decoder',
            'native_gguf_decode': True,
            **({'metax_stream_hnorm': True, 'metax_cross_frame_regions': True}
               if self.revision == 'compact-decode' else {}),
            'num_hidden_layers':40, 'source_num_hidden_layers':41,
            'imported_layer_indices': (40,) if self.mtp_phase in ('draft', 'catchup') else (
                tuple(range(41)) if self.mtp_phase == 'round' else tuple(range(40))),
            'hidden_size':hidden, 'vocab_size':vocab, 'page_size':page, 'context_capacity':capacity,
            'numerical_contract':'default', 'floating_point_contract':'strict', 'revision':self.revision,
            'mode':'decode-1', 'execution_phase':'decode', 'tokens_per_call':1,
            **({'speculative_decode_phase': self.mtp_phase, 'speculative_draft_steps': self.mtp_steps}
               if self.mtp_phase is not None else {})}).build()
        if self.mtp_phase in ('draft', 'catchup'):
            expected = {k for k in checkpoint.keys if k.startswith('blk.40.')} | {'token_embd.weight', 'output.weight'}
            if self.mtp_phase == 'catchup':
                expected = {k for k in expected if k.removeprefix('blk.40.') in {
                    'nextn.eh_proj.weight', 'nextn.enorm.weight', 'nextn.hnorm.weight',
                    'hc_attn_down_inject.weight', 'hc_attn_norm.weight', 'hc_attn_up.weight',
                    'indexer.k_proj.weight', 'indexer.k_norm.weight', 'attn_k.weight', 'attn_v.weight', 'attn_k_norm.weight',
                } or k == 'token_embd.weight'}
        elif self.mtp_phase == 'round':
            expected = set(checkpoint.keys)
        else:
            expected = {k for k in checkpoint.keys if not k.startswith('blk.40.')}
        if weights.keys() != expected:
            raise ImporterError(f'Qwen4 weight closure mismatch: {sorted(weights.keys() ^ expected)}')
        return verify_module(graph)
