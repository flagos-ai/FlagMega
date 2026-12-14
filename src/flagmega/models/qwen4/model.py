# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 model-local schedule inside the FlagMega C550 runtime.

A decode round is an ordered list of normal Triton launches on a caller-owned
MACA stream. Read-only GGML storage is separate from state and workspaces;
state/cache addresses do not change after construction or during reset.
"""
from dataclasses import dataclass
import threading

import torch
import triton
from triton.runtime.driver import driver

from flagmega.errors import RuntimeContractError
from .checkpoint import Encoding, SplitCheckpoint
from . import attention as a
from . import layers as l
from .quant import launch_activations, launch_project


PROMPT = (760, 6511, 314, 9338, 369)
VOCAB = 248320
PAGE = 256


@dataclass
class GDN:
    conv: torch.Tensor
    matrix: torch.Tensor


@dataclass
class QSA:
    k: torch.Tensor
    v: torch.Tensor
    index_raw: torch.Tensor
    index_pool: torch.Tensor
    selected: torch.Tensor


class Qwen4Decode:
    """Single physical C550, TP=1, B=1; use load_qwen4() for public loading."""

    _rms_reference_trial = False

    def __init__(self, checkpoint: SplitCheckpoint, *, max_context: int, diagnostic_layers=None):
        if (not torch.version.maca or torch.cuda.device_count() != 1 or
                torch.cuda.get_device_name(0) != 'MetaX C550' or
                driver.active.get_current_target().backend != 'maca'):
            raise RuntimeContractError('Qwen4 decode requires exactly one visible MACA C550.')
        if type(max_context) is not int or not 256 <= max_context <= 8192 or max_context % PAGE:
            raise RuntimeContractError('max_context must be a multiple of 256 between 256 and 8192.')
        if diagnostic_layers not in (None, 4):
            raise RuntimeContractError('Only the contiguous four-layer diagnostic is supported.')
        self.device = torch.device('cuda:0')
        self.max_context = max_context
        self.layer_count = 40 if diagnostic_layers is None else 4
        self.diagnostic = diagnostic_layers is not None
        self.views = checkpoint.tensors
        self.metadata = checkpoint.metadata
        self._thread = threading.get_ident()
        self._closed = False
        self._graph = None
        self.stream = torch.cuda.Stream(device=self.device)
        self._submitted = 0
        self._graph_nodes = None
        self._static_launches = None
        with torch.cuda.stream(self.stream):
            self._upload(checkpoint)
            self.states = []
            for i in range(self.layer_count):
                if i % 4 != 3:
                    self.states.append(GDN(self._buf((8192, 3)), self._buf((32, 128, 128))))
                else:
                    kv = [self._buf((max_context, d), torch.float16) for d in (512, 512, 128, 128)]
                    self.states.append(QSA(*kv, self._buf(512, torch.int32)))
            selected_pointers = [s.selected.data_ptr() for s in self.states if isinstance(s, QSA)]
            if len(set(selected_pointers)) != len(selected_pointers):
                raise RuntimeContractError('QSA layers have overlapping selected-index bindings.')
            self.pos = self._buf(1, torch.int32)
            self.token = self._buf(1, torch.int32)
            self.next = self._buf(1, torch.int32)
            self.prev = self._buf(2, torch.int32)
            self.page = self._buf(max_context // PAGE, torch.int32)
            self.ple_history = self._buf((9, 8192))
            self.logits = self._buf(VOCAB)
            self._alloc_workspace()
        self.reset()

    def _buf(self, shape, dtype=torch.float32):
        return torch.empty((shape,) if type(shape) is int else shape, dtype=dtype, device=self.device)

    def _upload(self, checkpoint):
        self.weights = {}
        resident = checkpoint.tensors
        if self.diagnostic:
            requested = {f'blk.{i}' for i in range(4)}
            resident = {name: v for name, v in resident.items()
                        if '.'.join(name.split('.')[:2]) in requested
                        or name in ('token_embd.weight', 'per_layer_token_embd.weight')}
        required = sum(v.nbytes for v in resident.values())
        free, _ = torch.cuda.mem_get_info(self.device)
        if free < required + 512 * 1024 ** 2:
            raise RuntimeContractError(f'Insufficient free C550 VRAM for {required} original packed bytes.')
        for name in resident:
            self.weights[name] = checkpoint.upload(name, self.device)
        got = sum(x.untyped_storage().nbytes() for x in self.weights.values())
        if got != required or len({x.data_ptr() for x in self.weights.values()}) != len(resident):
            raise RuntimeContractError('Native weight closure is not one nonaliasing byte range per tensor.')
        self.resident_weight_bytes = got

    def _alloc_workspace(self):
        self.work = {k: self._buf(n) for k, n in {
            'hc':8192, 'norm':8192, 'down_inject':260, 'low':256, 'gate':8192, 'mix':2048,
            'delta':2048, 'ple_x':2048, 'ple_k':8192, 'ple_v':2048, 'ple_qnorm':8192,
            'ple_knorm':8192, 'ple_norm':8192, 'ple_gated':8192, 'ple_gate':4,
            'ssm_raw':12288, 'ssm_ba':64, 'ssm_conv':8192, 'ssm_qk':4096, 'ssm_core':4096, 'ssm_gate':4096,
            'vec_qg':8192, 'vec_k':512, 'vec_v':512, 'vec_q':4096, 'index_q':512, 'index_q_rot':512,
            'index_k':128, 'index_scores':self.max_context // 4,
            'attn_scores':16 * self.max_context, 'attn_prob':16 * self.max_context,
            'attn_gate':4096, 'attn_pregate':4096,
            'router':256, 'route_prob':8, 'moe_gate':4096, 'moe_up':4096, 'moe_hidden':4096,
            'moe_down':16384, 'shared_up':512, 'shared_gate':512, 'shared_hidden':512,
            'shared_down':2048, 'shared_router':1,
            'logit_max': triton.cdiv(VOCAB, 1024), 'activation':8192,
        }.items()}
        self.work.update({k: self._buf(n, torch.int32) for k, n in {
            'route_ids':8, 'ple_rows':16, 'logit_ids':triton.cdiv(VOCAB, 1024),
        }.items()})
        self.work['kept'] = self._buf(self.max_context // 4, torch.bool)
        self.hash_parameters = tuple(torch.tensor(self.metadata[f'qwen4exp.ple.{k}'], dtype=torch.int64,
                                                  device=self.device)
                                     for k in ('head_offsets', 'head_vocab_sizes', 'layer_multipliers'))
        self._identity_page = torch.arange(self.max_context // PAGE, dtype=torch.int32, device=self.device)
        self._reverse_page = self._identity_page.flip(0)

    def _check(self):
        if self._closed or threading.get_ident() != self._thread:
            raise RuntimeContractError('Qwen4 decoder is closed or used from another thread.')

    def _scalar_weight(self, name):
        typ = {Encoding.F32: torch.float32, Encoding.F16: torch.float16, Encoding.BF16: torch.bfloat16}
        return self.weights[name].view(typ[self.views[name].encoding])

    def _proj(self, name, x, y, routes=None, *, routed_input=False):
        view = self.views[name]
        prepared = launch_activations(view, x, self.work['activation'], routes=8 if routed_input else 1)
        if prepared is not x:
            self._launches += 1
        launch_project(view, self.weights[name], prepared, y, routes, routed_input=routed_input)
        self._launches += 1

    def _launch(self, op, grid, *args, warps=4):
        op[grid](*args, num_warps=warps, enable_fp_fusion=False)
        self._launches += 1

    def _hc_mix(self, prefix, *, head=False, trace=None):
        w, L, P, D = self.work, self._launch, self._proj, self._scalar_weight
        L(l.rms, (4,), w['hc'], D(prefix + 'norm.weight'), w['norm'], 2048, True, self._rms_reference_trial)
        P(prefix + ('down.weight' if head else 'down_inject.weight'), w['norm'], w['down_inject'])
        L(l.silu_scaled, (1,), w['down_inject'], w['low'], 256, 256, .25)
        P(prefix + 'up.weight', w['low'], w['gate'])
        L(l.hc_reduce, (8,), w['norm'], w['gate'], w['mix'])
        if trace is not None:
            for name in ('norm','gate','low','down_inject'):
                trace(name, w[name])

    def _ple(self, tap):
        w, L, P, D = self.work, self._launch, self._proj, self._scalar_weight
        L(l.ple_gather, (16,), self.weights['per_layer_token_embd.weight'], self.token, self.prev,
          *self.hash_parameters, w['ple_rows'], w['ple_x'], warps=2)
        tap('ple_embd', w['ple_x']); tap('ple_rows', w['ple_rows'])
        P('blk.1.ple_key.weight', w['ple_x'], w['ple_k'])
        P('blk.1.ple_value.weight', w['ple_x'], w['ple_v'])
        L(l.rms, (4,), w['ple_k'], D('blk.1.ple_norm_key.weight'), w['ple_knorm'], 2048, True)
        L(l.rms, (4,), w['hc'], D('blk.1.ple_norm_query.weight'), w['ple_qnorm'], 2048, True)
        L(l.ple_gate, (4,), w['ple_qnorm'], w['ple_knorm'], w['ple_v'], w['ple_gate'], w['ple_gated'])
        tap('ple_gate-1', w['ple_gate']); tap('ple_gated_value-1', w['ple_gated'])
        L(l.rms, (4,), w['ple_gated'], D('blk.1.ple_norm_conv.weight'), w['ple_norm'], 2048, True)
        L(l.ple_add, (32,), w['hc'], w['ple_gated'], w['ple_norm'], self.ple_history,
          D('blk.1.ple_conv1d.weight'), self.pos)
        tap('ple_post-1', w['hc'])

    def _gdn(self, i, p, tap):
        w, L, P, D = self.work, self._launch, self._proj, self._scalar_weight
        st = self.states[i]
        P(p + 'attn_qkv_gate.weight', w['mix'], w['ssm_raw'])
        P(p + 'ssm_beta_alpha.weight', w['mix'], w['ssm_ba'])
        tap(f'linear_attn_qkvz-{i}', w['ssm_raw']); tap(f'beta_alpha-{i}', w['ssm_ba'])
        L(l.gdn_convolution, (32,), w['ssm_raw'], st.conv, D(p + 'ssm_conv1d.weight'), w['ssm_conv'])
        tap(f'conv_output_silu-{i}', w['ssm_conv'])
        L(l.gdn_l2, (32,), w['ssm_conv'], w['ssm_qk'], warps=2)
        tap(f'q_conv_predelta-{i}', w['ssm_qk'][:2048]); tap(f'k_conv_predelta-{i}', w['ssm_qk'][2048:])
        L(l.gdn_update, (32, 32), w['ssm_conv'], w['ssm_qk'], w['ssm_ba'], D(p + 'ssm_a'),
          D(p + 'ssm_dt.bias'), st.matrix, w['ssm_core'])
        tap(f'gdn_core-{i}', w['ssm_core']); tap(f'new_state-{i}', st.matrix)
        L(l.gdn_output_norm_gate, (32,), w['ssm_core'], w['ssm_raw'], D(p + 'ssm_norm.weight'), w['ssm_gate'], warps=2)
        tap(f'final_output-{i}', w['ssm_gate'])
        P(p + 'ssm_out.weight', w['ssm_gate'], w['delta'])
        tap(f'gdn_output-{i}', w['delta'])

    def _qsa(self, i, p, tap):
        w, L, P, D = self.work, self._launch, self._proj, self._scalar_weight
        n, st = self.max_context, self.states[i]
        P(p + 'indexer.k_proj.weight', w['mix'], w['index_k'])
        P(p + 'indexer.q_proj.weight', w['mix'], w['index_q'])
        L(a.index_write, (1,), w['index_k'], st.index_raw, st.index_pool,
          D(p + 'indexer.k_norm.weight'), self.pos, self.page, warps=2)
        L(a.index_query, (4,), w['index_q'], D(p + 'indexer.q_norm.weight'), w['index_q_rot'], self.pos, warps=2)
        L(a.index_score, (triton.cdiv(n // 4, 4),), w['index_q_rot'], st.index_pool, self.page,
          self.pos, w['index_scores'], n // 4)
        L(a.select_blocks, (1,), w['index_scores'], self.pos, w['kept'], st.selected, n // 4,
          triton.next_power_of_2(max(n // 4, 512)))
        L(a.mark_blocks, (1,), st.selected, w['kept'])
        tap(f'indexer_k_raw-{i}', w['index_k']); tap(f'indexer_q-{i}', w['index_q_rot'])
        tap(f'indexer_score-{i}', w['index_scores']); tap(f'selected_blocks-{i}', st.selected)
        P(p + 'attn_q.weight', w['mix'], w['vec_qg'])
        P(p + 'attn_k.weight', w['mix'], w['vec_k'])
        P(p + 'attn_v.weight', w['mix'], w['vec_v'])
        L(a.qk_rope_write, (16,), w['vec_qg'], w['vec_k'], w['vec_v'], D(p + 'attn_q_norm.weight'),
          D(p + 'attn_k_norm.weight'), w['vec_q'], st.k, st.v, self.pos, self.page)
        tap(f'Qcur-{i}', w['vec_q'])
        L(a.attention_logits, (16, triton.cdiv(n, 4)), w['vec_q'], st.k,
          w['attn_scores'], self.pos, self.page, w['kept'], n)
        L(a.attention_softmax, (16,), w['attn_scores'], w['attn_prob'], n, triton.next_power_of_2(n))
        L(a.attention_value, (16, 32), st.v, w['attn_prob'], w['vec_qg'], self.pos, self.page,
          w['attn_gate'], w['attn_pregate'], n, self.diagnostic)
        if self.diagnostic:
            tap(f'kq_soft_max-{i}', w['attn_prob']); tap(f'attn_pregate-{i}', w['attn_pregate'])
        P(p + 'attn_output.weight', w['attn_gate'], w['delta'])
        tap(f'attn_output-{i}', w['delta'])

    def _moe(self, i, p, tap):
        w, L, P = self.work, self._launch, self._proj
        P(p + 'ffn_gate_inp.weight', w['mix'], w['router'])
        L(l.route_top8, (1,), w['router'], w['route_ids'], w['route_prob'])
        tap(f'ffn_moe_logits-{i}', w['router']); tap(f'ffn_moe_topk-{i}', w['route_ids'])
        tap(f'ffn_moe_weights_norm-{i}', w['route_prob'])
        P(p + 'ffn_gate_exps.weight', w['mix'], w['moe_gate'], w['route_ids'])
        P(p + 'ffn_up_exps.weight', w['mix'], w['moe_up'], w['route_ids'])
        L(l.gate_up, (16,), w['moe_gate'], w['moe_up'], w['moe_hidden'], 4096)
        P(p + 'ffn_down_exps.weight', w['moe_hidden'], w['moe_down'], w['route_ids'], routed_input=True)
        tap(f'ffn_moe_gate-{i}', w['moe_gate']); tap(f'ffn_moe_up-{i}', w['moe_up'])
        tap(f'ffn_moe_swiglu-{i}', w['moe_hidden']); tap(f'ffn_moe_down-{i}', w['moe_down'])
        P(p + 'ffn_gate_shexp.weight', w['mix'], w['shared_gate'])
        P(p + 'ffn_up_shexp.weight', w['mix'], w['shared_up'])
        L(l.gate_up, (2,), w['shared_gate'], w['shared_up'], w['shared_hidden'], 512)
        P(p + 'ffn_down_shexp.weight', w['shared_hidden'], w['shared_down'])
        P(p + 'ffn_gate_inp_shexp.weight', w['mix'], w['shared_router'])
        L(l.moe_combine, (8,), w['moe_down'], w['route_prob'], w['shared_down'], w['shared_router'], w['delta'])
        tap(f'ffn_out-{i}', w['delta'])

    def _step(self, tap=None, *, layer_entry=None):
        if tap is None:
            def tap(_name, _value):
                pass
        self._launches = 0
        w, L = self.work, self._launch
        L(l.start_embedding, (4,), self.weights['token_embd.weight'], self.token, w['hc'])
        tap('hc_init', w['hc'])
        for i in range(self.layer_count):
            p = f'blk.{i}.'
            if layer_entry is not None:
                layer_entry(i)
            if i == 1:
                self._ple(tap)
            self._hc_mix(p + 'hc_attn_')
            tap(f'hc_attn_mixed-{i}', w['mix']); tap(f'hc_attn_raw_inject-{i}', w['down_inject'][256:])
            (self._qsa if i % 4 == 3 else self._gdn)(i, p, tap)
            L(l.hc_residual, (4, 8), w['hc'], w['delta'], w['down_inject'])
            tap(f'hc_attn_combine-{i}', w['hc'])
            self._hc_mix(p + 'hc_ffn_')
            tap(f'hc_ffn_mixed-{i}', w['mix']); tap(f'hc_ffn_raw_inject-{i}', w['down_inject'][256:])
            self._moe(i, p, tap)
            L(l.hc_residual, (4, 8), w['hc'], w['delta'], w['down_inject'])
            tap(f'l_last-{i}', w['hc'])
        L(l.advance, (1,), self.token, self.prev, self.pos, warps=1)
        if self.diagnostic:
            return
        self._hc_mix('output_hc_', head=True)
        tap('result_norm', w['mix'])
        self._proj('output.weight', w['mix'], self.logits)
        n = triton.cdiv(VOCAB, 1024)
        L(l.argmax_chunks, (n,), self.logits, w['logit_max'], w['logit_ids'], VOCAB, 1024)
        L(l.argmax_feedback, (1,), w['logit_max'], w['logit_ids'], self.token, self.next,
          n, triton.next_power_of_2(n))

    def reset(self, *, reverse_pages=False):
        """Clear all sequence-owned state in place without replacing capture bindings."""
        self._check()
        with torch.cuda.stream(self.stream):
            self.page.copy_(self._reverse_page if reverse_pages else self._identity_page)
            for state in self.states:
                for x in vars(state).values():
                    x.zero_()
            self.pos.zero_(); self.prev.fill_(-1); self.ple_history.zero_()
            self.token.zero_(); self.next.fill_(-1)
        self._submitted = 0

    def _capacity(self):
        if self._submitted >= self.max_context:
            raise RuntimeContractError('Sequence exceeds the prepared Qwen4 context capacity.')

    def _set_token(self, token):
        if type(token) is not int or not 0 <= token < VOCAB:
            raise RuntimeContractError(f'Invalid Qwen4 token ID: {token!r}')
        self.token.fill_(token)

    def diagnostic_step(self, token, tap):
        self._check(); self._capacity()
        if not self.diagnostic:
            raise RuntimeContractError('Layer taps are confined to the four-layer diagnostic.')
        with torch.cuda.stream(self.stream):
            self._set_token(token)
            self._step(tap)
        self._submitted += 1
        self.stream.synchronize()

    def prepare(self):
        """Warm exact bindings then capture the production step once."""
        self._check()
        if self.diagnostic or self._graph is not None or self._submitted:
            raise RuntimeContractError('Capture requires an unused, complete Qwen4 decoder.')
        with torch.cuda.stream(self.stream):
            self._step()
        self.stream.synchronize()
        self.reset()
        self.stream.synchronize()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=self.stream):
            self._step()
        graph.instantiate()
        self.stream.synchronize()
        self._graph = graph
        self._static_launches = self._launches
        self._graph_nodes = self._check_topology()
        self.reset()
        self.stream.synchronize()

    def _check_topology(self):
        import ctypes as c
        import os
        sdk = os.environ.get('MACA_PATH')
        library = os.path.join(sdk, 'lib/libmcruntime.so') if sdk else 'libmcruntime.so'
        try:
            lib = c.CDLL(library)
        except OSError as error:
            raise RuntimeContractError(
                'Cannot load the MACA runtime; set MACA_PATH to the SDK root '
                'or make libmcruntime.so available to the dynamic linker.'
            ) from error
        ptr = c.c_void_p
        nodes = lib.mcGraphGetNodes
        nodes.argtypes = [ptr, c.POINTER(ptr), c.POINTER(c.c_size_t)]
        nodes.restype = c.c_int
        kind = lib.mcGraphNodeGetType
        kind.argtypes = [ptr, c.POINTER(c.c_int)]
        kind.restype = c.c_int
        handle = ptr(self._graph.raw_cuda_graph())
        n = c.c_size_t()
        if nodes(handle, None, c.byref(n)) or n.value != self._static_launches:
            raise RuntimeContractError(f'Expected one graph node per ordinary launch; got {n.value} vs {self._static_launches}.')
        handles = (ptr * n.value)()
        if nodes(handle, handles, c.byref(n)):
            raise RuntimeContractError('Could not inspect captured MACA Graph.')
        for node in handles:
            ty = c.c_int(-1)
            if kind(node, c.byref(ty)) or ty.value != 0:
                raise RuntimeContractError(f'Non-kernel node in Qwen4 capture: {ty.value}.')
        return n.value

    def prefill(self, token_ids):
        self._check()
        if self._graph is None or self._submitted or not token_ids or len(token_ids) > self.max_context:
            raise RuntimeContractError('Prefill requires a prepared, reset decoder and nonempty bounded input.')
        for token in token_ids:
            if type(token) is not int or not 0 <= token < VOCAB:
                raise RuntimeContractError(f'Invalid Qwen4 prompt token ID: {token!r}')
        with torch.cuda.stream(self.stream):
            for token in token_ids:
                self._set_token(token)
                self._graph.replay()
            self._submitted = len(token_ids)
            return int(self.next.item())

    def decode(self):
        self._check(); self._capacity()
        if self._graph is None or not self._submitted:
            raise RuntimeContractError('Decode requires a prepared and prefilled Qwen4 decoder.')
        with torch.cuda.stream(self.stream):
            self._graph.replay()
            self._submitted += 1
            return int(self.next.item())

    @property
    def graph_nodes(self):
        return self._graph_nodes

    def close(self):
        if self._closed:
            return
        self._check()
        self.stream.synchronize()
        if self._graph is not None:
            self._graph.reset()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()