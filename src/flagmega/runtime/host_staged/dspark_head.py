# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device bindings for shortlist screening and the fixed-length Markov walk."""

import os
from contextlib import suppress
from functools import partial

import torch

from flagmega.contracts.runtime import load_runtime_host
from flagmega.errors import RuntimeContractError
from flagmega.runtime.backends.triton.precompiled import launch_helper_kernel
from flagmega.runtime.hal import device_hal_for_device
from flagmega.runtime.host_staged.verify_head import head_plane_views

BRANCH_STEPS = ((0, 1), (0, 2), (1, 1), (2, 1))
TREE_STEPS = 5
CANDIDATES = 512
DRAFT_VOCAB_SIZE = 32768
MARKOV_TILE = 1024


def resolve_packed_head_weights(get_weights, config, device):
    if (get_weights is None or device.type != "cuda" or torch.version.hip is not None
            or not config.enable_confidence_head or config.markov_rank != 256
            or config.hidden_size % 1024 or not 1 <= config.draft_tokens <= 16
            or config.vocab_size < 16):
        return None
    with suppress(RuntimeContractError):
        weights = get_weights()
        if weights is None:
            return None
        codes, scales = weights
        if (codes.device == scales.device and codes.device.type == "cuda"
                and (device.index is None or codes.device.index == device.index)
                and codes.dtype == torch.uint8 and scales.dtype == torch.float16
                and codes.shape == (config.vocab_size, config.hidden_size)
                and scales.shape == (config.vocab_size, config.hidden_size // 32)
                and codes.is_contiguous() and scales.is_contiguous()
                and torch.cuda.get_device_capability(codes.device) == (12, 0)):
            return weights
    return None


def _kernel(name):
    return getattr(load_runtime_host().triton_helper_family("sm120_dspark_head"), name)


def _draft_vocab_ids(codes, markov2):
    vocab = codes.shape[0]
    size = int(os.environ.get("FLAGMEGA_DSPARK_DRAFT_VOCAB_SIZE", DRAFT_VOCAB_SIZE))
    if size < 0:
        raise ValueError("FLAGMEGA_DSPARK_DRAFT_VOCAB_SIZE must be nonnegative.")
    if size == 0 or size >= vocab:
        return None
    path = os.environ.get("FLAGMEGA_DSPARK_DRAFT_VOCAB_PATH")
    if path:
        ids = torch.load(path, map_location="cpu", weights_only=True)
        if (not isinstance(ids, torch.Tensor) or ids.shape != (size,)
                or ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError(f"Expected a {size}-element INT32 or INT64 draft vocabulary.")
        ordered = ids.sort().values
        if ordered[0] < 0 or ordered[-1] >= vocab or torch.any(ordered[1:] == ordered[:-1]):
            raise ValueError("Draft vocabulary IDs must be unique and in the target vocabulary.")
    else:
        weight, scale = markov2
        scores = torch.empty(vocab, device=weight.device, dtype=torch.float32)
        for start in range(0, vocab, 8192):
            stop = min(start + 8192, vocab)
            norms = torch.linalg.vector_norm(weight[start:stop].float(), dim=1)
            scores[start:stop] = norms * scale.reshape(-1)[start:stop].abs()
        ids = torch.argsort(scores, descending=True, stable=True)[:size]
    tiles, remainder = divmod(size, MARKOV_TILE)
    # Transpose rank order so the hottest tokens occupy distinct CTAs.
    complete = ids[:tiles * MARKOV_TILE].reshape(MARKOV_TILE, tiles).T.reshape(-1)
    if remainder:
        complete = torch.cat((complete, ids[tiles * MARKOV_TILE:]))
    return complete.to(device=codes.device, dtype=torch.int32)


class PackedDSparkHead:
    """Use views of resident target weights and keep the dependent walk on the GPU."""

    def __init__(self, weights, markov1, markov2, confidence_weight, confidence_bias, rows):
        codes, self.scales = weights
        self.planes = head_plane_views(codes)
        self.vocab, self.width = codes.shape
        self.rows = rows
        self.device = codes.device
        self.rank = markov1[0].shape[1]
        self.markov1 = (markov1[0].view(torch.int32), markov1[1])
        self.draft_vocab_ids = _draft_vocab_ids(codes, markov2)
        self.draft_vocab_size = self.vocab if self.draft_vocab_ids is None else self.draft_vocab_ids.numel()
        self.k = min(CANDIDATES, 1 << (self.vocab.bit_length() - 1))
        self.markov2 = (markov2[0].view(torch.int32), markov2[1])
        if self.draft_vocab_ids is not None:
            self._init_shortlist(markov2)
        self.confidence_weight = confidence_weight[:self.width]
        self.confidence_markov = confidence_weight[self.width:]
        self.confidence_bias = confidence_bias
        self.hal = device_hal_for_device(torch, self.device)
        self.coarse = torch.empty((rows, self.draft_vocab_size), device=self.device, dtype=torch.float32)
        self.hidden = torch.empty((rows, self.width), device=self.device, dtype=torch.float32)
        self.logits = torch.empty(self.k, device=self.device, dtype=torch.float32)
        if self.draft_vocab_ids is None:
            self.joint = torch.empty(self.vocab, device=self.device, dtype=torch.float32)
            self.top_values = torch.empty_like(self.logits)
        id_dtype = torch.int64 if self.draft_vocab_ids is None else torch.int32
        self.ids = torch.empty(self.k, device=self.device, dtype=id_dtype)
        self.hidden_confidence = torch.empty(rows, device=self.device, dtype=torch.float32)
        self.anchor = torch.zeros((), device=self.device, dtype=torch.int32)
        self._anchor_host = torch.empty((), dtype=torch.int32, device="cpu", pin_memory=self.device.type == "cuda")
        self.set_active_steps(rows)
        self._graph = None
        self._tree_enabled = False

    def _init_shortlist(self, markov2):
        ids = self.draft_vocab_ids
        n, h = self.draft_vocab_size, self.width
        self.short_i4 = os.environ.get("FLAGMEGA_DSPARK_SHORTLIST_I4", "1") != "0"
        self.short_weight = torch.empty(
            (n, h // 2) if self.short_i4 else (n, h), device=self.device,
            dtype=torch.uint8 if self.short_i4 else torch.float8_e4m3fn,
        )
        self.short_scale = torch.empty(n, device=self.device, dtype=torch.float32)
        self._launch("pack_shortlist_weights", (-(-n // 4),),
                     (ids, *self.planes, self.scales, self.short_weight, self.short_scale, h, n, 4, self.short_i4))
        self.markov2 = (markov2[0].index_select(0, ids).view(torch.int32), markov2[1].index_select(0, ids))
        self.markov_tiles = -(-n // MARKOV_TILE)
        self.k = 32
        self.candidates = 2 * self.markov_tiles
        self.cand_short_ids = torch.empty(self.candidates, device=self.device, dtype=torch.int32)
        self.cand_bonus = torch.empty(self.candidates, device=self.device, dtype=torch.float32)
        self.cand_score = torch.empty_like(self.cand_bonus)
        self.branch_confidence = torch.empty(len(BRANCH_STEPS), device=self.device, dtype=torch.float32)
        self.short_codes = torch.empty(
            (self.rows, h), device=self.device, dtype=torch.int8 if self.short_i4 else torch.float8_e4m3fn,
        )
        self.short_input_scale = torch.empty(self.rows, device=self.device, dtype=torch.float32)
        self.joint_conf = torch.empty((), device=self.device, dtype=torch.float32)
        self.conf_threshold = float(os.environ.get("FLAGMEGA_DSPARK_EARLY_EXIT_CONF", "0.05"))
        if not 0.0 <= self.conf_threshold <= 1.0:
            raise ValueError("FLAGMEGA_DSPARK_EARLY_EXIT_CONF must be between 0 and 1.")

    def _launch(self, name, grid, args, *, stages=3, warps=4):
        return launch_helper_kernel(f"dspark_head.{name}", partial(_kernel, name), grid, args,
                             {"num_warps": warps, "num_stages": stages}, device=self.device)

    def set_active_steps(self, steps):
        steps = min(self.rows, max(0, steps))
        if getattr(self, "active_steps", None) == steps:
            return
        self.active_steps = steps
        tree_rows = min(steps, TREE_STEPS) if self.draft_vocab_ids is not None else 0
        branch_rows = len(BRANCH_STEPS) if tree_rows else 0
        size = 2 * steps + 8 * tree_rows + 2 * branch_rows
        self.readout = torch.empty(size, device=self.device, dtype=torch.float32)
        result, top_ids, top_probs, branches = self.readout.split(
            (2 * steps, 4 * tree_rows, 4 * tree_rows, 2 * branch_rows),
        )
        self.result = result.view(2, steps)
        self.output_ids = self.result[0].view(torch.int32)
        self.confidences = self.result[1]
        self.top4_ids = top_ids.view(torch.int32).view(tree_rows, 4)
        self.top4_probs = top_probs.view(tree_rows, 4)
        self.branch_ids = branches.view(torch.int32).view(branch_rows, 2)
        self.branch_ids[:, 0].fill_(-1)
        self.branch_ids[:, 1].zero_()
        self._graph = None

    def unpack_readout(self, readout):
        steps = self.active_steps
        return readout[:steps].view(torch.int32).tolist(), readout[steps:2 * steps].tolist()

    def launch_step_input(self, args, commit):
        taps, control, commit_taps, commit_positions, bounds, positions, block_size, tap_width = args
        tile = 1024
        return self._launch(
            "gather_commit_taps", (-(-(block_size * tap_width) // tile) if commit else 1,),
            (taps, control, commit_taps, commit_positions, bounds, positions, self.anchor,
             tap_width, block_size, commit, tile), stages=1,
        )

    def scatter_commit(self, control, sources, k_ring, v_ring, block_size):
        layers, window, heads, width = k_ring.shape
        return self._launch(
            "commit_ring_scatter", (2 * layers,),
            (control, sources, k_ring, v_ring, window, heads * width, block_size, 256), stages=1,
        )

    def _walk(self):
        if self.active_steps == 0:
            return
        self._screen()
        if self.draft_vocab_ids is not None:
            self._walk_shortlist()
            return
        torch.mv(self.hidden, self.confidence_weight, out=self.hidden_confidence)
        self.hidden_confidence.add_(self.confidence_bias)
        tile = 32
        for step in range(self.active_steps):
            self._launch(
                "screen_markov", (-(-self.vocab // tile),),
                (*self.markov1, *self.markov2, self.coarse, self.anchor, self.output_ids, self.joint,
                 self.hidden_confidence, self.confidence_markov, self.confidences,
                 self.vocab, self.rank, tile, step),
            )
            torch.topk(self.joint, self.k, sorted=False, out=(self.top_values, self.ids))
            self._launch("refine_head", (self.k // 4,),
                         (self.hidden, *self.planes, self.scales, self.ids, self.logits, self.vocab, self.width, step))
            self._launch("pick_markov", (1,), (self.ids, self.logits, self.joint, self.coarse, self.output_ids,
                                               self.vocab, self.k, step))

    def _walk_shortlist(self):
        for step in range(self.active_steps):
            self._pick_shortlist_step(step)
        if self._tree_enabled:
            for i, (parent_step, rank) in enumerate(BRANCH_STEPS):
                if parent_step + 1 < self.active_steps:
                    self._pick_shortlist_step(parent_step + 1, parent_step, rank, i)

    def _pick_shortlist_step(self, step, parent_step=-1, rank=1, branch_index=None):
        branch = None if branch_index is None else self.branch_ids[branch_index]
        branch_confidence = None if branch_index is None else self.branch_confidence[branch_index]
        self._launch(
            "screen_markov_top2_early_exit", (self.markov_tiles,),
            (*self.markov1, *self.markov2, self.coarse, self.anchor, self.output_ids,
             self.cand_short_ids, self.cand_bonus, self.hidden_confidence, self.confidence_markov,
             self.confidences, self.joint_conf, self.draft_vocab_size, self.rank, MARKOV_TILE,
             step, self.conf_threshold, self.cand_score, self.top4_ids, self.top4_probs, parent_step, rank,
             branch_confidence),
        )
        self._launch(
            "refine_and_pick_top32_markov", (1,),
            (self.hidden, *self.planes, self.scales, self.draft_vocab_ids, self.cand_short_ids,
             self.cand_bonus, self.cand_score, self.output_ids, self.confidences, self.joint_conf,
             self.top4_ids, self.top4_probs, self.vocab, self.width, self.draft_vocab_size,
             self.candidates, step, self.conf_threshold, 8, branch, parent_step, rank,
             step < TREE_STEPS, branch_confidence),
            warps=8,
        )

    def enable_tree(self):
        if self.draft_vocab_ids is None or self.rows < 3:
            return False
        if not self._tree_enabled:
            self._graph = None
            self._tree_enabled = True
        return True

    def tree_candidates(self, readout=None):
        if readout is None:
            readout = self.readout.cpu()
        steps = self.active_steps
        rows = self.top4_ids.shape[0]
        ids, probs, branches = readout[2 * steps:].split((4 * rows, 4 * rows, self.branch_ids.numel()))
        children = branches.view(torch.int32).view(-1, 2)
        return (ids.view(torch.int32).view(rows, 4).tolist(), probs.view(rows, 4).tolist(),
                list(zip(children[:, 0].tolist(), children[:, 1].view(torch.float32).tolist(), strict=True)))

    def _screen(self):
        if self.draft_vocab_ids is None:
            self._launch(
                "screen_head", (-(-self.vocab // 32),),
                (self.hidden, *self.planes[:2], self.scales, self.coarse,
                 self.active_steps, self.vocab, self.width, 32, 128),
                stages=1,
            )
            return
        self._launch(
            "prep_shortlist_hidden", (self.active_steps,),
            (self.hidden, self.confidence_weight, self.confidence_bias, self.short_codes,
             self.short_input_scale, self.hidden_confidence, self.width),
        )
        tile = 128
        self._launch(
            "screen_head_shortlist_i4" if self.short_i4 else "screen_head_shortlist_fp8",
            (-(-self.draft_vocab_size // tile),),
            (self.short_codes, self.short_input_scale, self.short_weight, self.short_scale, self.coarse,
             self.active_steps, self.draft_vocab_size, self.width, tile, 256 if self.short_i4 else 128),
            warps=8 if self.short_i4 else 4,
        )

    def _capture_walk(self):
        self._walk()
        if (os.environ.get("FLAGMEGA_DISABLE_CUDA_GRAPH") == "1"
                or os.environ.get("FLAGMEGA_DISABLE_DEVICE_GRAPH") == "1"
                or not self.hal.supports_triton_step_graph(self.device)):
            return
        stream = self.hal.create_stream(self.device)
        caller = self.hal.current_stream(self.device)
        stream.wait_stream(caller)
        graph = self.hal.graph_cls(torch)()
        with self.hal.graph_ctx(torch)(graph, stream=stream, capture_error_mode="thread_local"):
            self._walk()
        caller.wait_stream(stream)
        self._graph = graph
        graph.replay()

    def bind_hidden(self, output):
        """Bind a stable compiled drafter output before capturing the head."""
        if self.draft_vocab_ids is not None:
            if self._graph is not None or output.shape != self.hidden.shape or not output.is_contiguous():
                raise ValueError("A packed DSpark head requires a stable contiguous output of the expected shape.")
            self.hidden = output

    def enqueue(self, anchor, hidden):
        """Launch the head on the caller's stream after its hidden-state producer."""
        with self.hal.device_context(torch, self.device):
            if self.hidden is not hidden:
                self.hidden.copy_(hidden)
            self._anchor_host.fill_(anchor)
            self.anchor.copy_(self._anchor_host, non_blocking=True)
            if self._graph is None:
                self._capture_walk()
            else:
                self._graph.replay()

    def read_selection(self):
        return self.unpack_readout(self.readout.cpu())

    @torch.inference_mode()
    def select(self, anchor, hidden):
        self.enqueue(anchor, hidden)
        return self.read_selection()
