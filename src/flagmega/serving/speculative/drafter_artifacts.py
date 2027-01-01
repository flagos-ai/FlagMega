# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind compiled DFlash2 artifacts and their fixed-address CUDA graph inputs."""

import json
from pathlib import Path

import torch

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal import device_hal_for_device
from flagmega.runtime.memory.readonly import SharedReadonlyPool
from flagmega.serving.speculative.drafter_config import config_from_module


def commit_readonly_options(root: Path, device):
    step_manifest = root / "commit_step" / "artifact.json"
    if not step_manifest.is_file():
        return {}
    commit_manifest = root / "commit" / "artifact.json"
    commit = json.loads(commit_manifest.read_text()).get("rdata") or {}
    step = json.loads(step_manifest.read_text()).get("rdata") or {}
    if (commit.get("sha256") and commit.get("sha256") == step.get("sha256")
            and commit.get("nbytes") and commit.get("nbytes") == step.get("nbytes")):
        return {"shared_rdata": SharedReadonlyPool(commit["nbytes"], device=device)}
    return {}


def load_commit_step(root, config, dev, commit_stream, load_artifact, readonly_options):
    if not (root / "commit_step" / "artifact.json").is_file():
        return None
    cs_rt = load_artifact(root / "commit_step", device=dev, **readonly_options)
    if config_from_module(cs_rt.ir_module) != config:
        raise RuntimeContractError("Compiled DFlash2 commit_step artifact has a mismatched config.")
    if commit_stream is not None:
        cs_rt._fixed_graph_stream = commit_stream
    cs_outs = tuple(
        torch.empty((config.block_size, config.num_key_value_heads, config.head_dim), dtype=torch.bfloat16, device=dev)
        for _ in range(2 * config.num_hidden_layers)
    )
    hal = device_hal_for_device(torch, dev)

    def commit_step_fn(taps: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, ...]:
        args = (taps, positions, *cs_outs)
        if not cs_rt.prepared:
            cs_rt.prepare(*args)
        active = hal.current_stream(dev)
        cs_rt.run_into(*args, stream=None if active is None else hal.stream_handle(active))
        return cs_outs

    return commit_step_fn


def load_selector_codebooks(root: Path) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    codebook_file = root / "selector_codebooks.safetensors"
    if not codebook_file.is_file():
        return None, None
    from safetensors import safe_open

    with safe_open(str(codebook_file), framework="pt", device="cpu") as storage:
        keys = set(storage.keys())
        if "predecessor_codebook" in keys and "successor_codebook" in keys:
            return storage.get_tensor("predecessor_codebook"), storage.get_tensor("successor_codebook")
    return None, None


class DrafterStepGraph:
    """Capture the compiled drafter and its transfers at stable buffer addresses."""

    def __init__(self, drafter, taps):
        self.drafter = drafter
        self.taps = taps
        self.graphs = {}
        self._step_host = None
        self._step_sources = None
        self.reset()

    def reset(self):
        self._queued_taps = None
        self._staged_anchor = None
        self.readout = None

    def queue_taps(self, taps, accepted_slots, position):
        """Defer data movement until the next draft graph can consume the taps."""
        if taps.data_ptr() != self.taps.data_ptr():
            return False
        self._queued_taps = position, accepted_slots
        return True

    def _allocate_step_buffers(self):
        # One pinned transfer contains 22 INT32 control words and a BF16 embedding row.
        control_bytes = (6 + 16) * 4
        drafter = self.drafter
        size = control_bytes + drafter.hidden_size * 2
        self._step_host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        self._step_device = torch.empty(size, dtype=torch.uint8, device=drafter.device)
        self._step_control = self._step_host[:control_bytes].view(torch.int32).numpy()
        self._step_embedding = self._step_host[control_bytes:].view(torch.bfloat16)
        self._device_control = self._step_device[:control_bytes].view(torch.int32)
        self._device_embedding = self._step_device[control_bytes:].view(torch.bfloat16)
        self._step_readout = torch.empty_like(drafter._dspark_head.readout, device="cpu", pin_memory=True)
        self._draft_ready = drafter._hal.create_event()

    def stage_anchor(self, anchor, gather_rows=None, *, gather_row_into=None):
        if self._step_host is None:
            self._allocate_step_buffers()
        if gather_row_into is not None:
            gather_row_into(anchor, memoryview(self._step_host.numpy())[self._step_control.nbytes:])
        else:
            self._step_embedding.copy_(gather_rows([anchor])[0])
        self._staged_anchor = anchor

    def _enqueue_step(self, commit):
        drafter = self.drafter
        head = drafter._dspark_head
        drafter._block_embeds[0].copy_(self._device_embedding)
        head.launch_step_input(
            (self.taps, self._device_control, drafter._commit_taps, drafter._commit_pos,
             drafter._prefix_bounds, drafter._positions, drafter.block_size, drafter.tap_width),
            commit,
        )
        if commit:
            outputs = drafter._commit_step_fn(drafter._commit_taps, drafter._commit_pos)
            if self._step_sources is None:
                self._step_sources = torch.tensor(
                    [output.data_ptr() for output in outputs], dtype=torch.int64, device=drafter.device,
                )
            head.scatter_commit(
                self._device_control, self._step_sources, drafter._k_ring, drafter._v_ring, drafter.block_size,
            )
        drafter._draft_fn(
            drafter._block_embeds, drafter._positions, drafter._prefix_bounds, drafter._k_views, drafter._v_views,
        )
        head._walk()
        self._step_readout.copy_(head.readout, non_blocking=True)

    def run(self, anchor, position, on_queued):
        drafter = self.drafter
        if self._step_host is None:
            self._allocate_step_buffers()
        if self._staged_anchor != anchor:
            ids = torch.tensor([anchor], dtype=torch.int64)
            self._step_embedding.copy_(drafter._embed_fn(ids)[0])
        commit_pos, slots = self._queued_taps or (position, ())
        keep = len(slots)
        end = drafter._end
        if keep:
            end = commit_pos + keep if end is None else max(end, commit_pos + keep)
        limit = 0 if end is None else min(position, end)
        start = max(drafter.min_pos, limit - drafter.window)
        if limit <= start:
            start, limit = 0, 0
        self._step_control[:6] = commit_pos, keep, start, limit, position, anchor
        self._step_control[6:6 + keep] = slots
        commit = keep > 0
        self._step_device.copy_(self._step_host, non_blocking=True)
        caller = drafter._hal.current_stream(drafter.device)
        if drafter._done is not None:
            caller.wait_event(drafter._done)
        graph = self.graphs.get(commit)
        if graph is None:
            self._enqueue_step(commit)
            stream = drafter._hal.create_stream(drafter.device)
            stream.wait_stream(caller)
            graph = drafter._hal.graph_cls(torch)()
            with drafter._hal.graph_ctx(torch)(graph, stream=stream, capture_error_mode="thread_local"):
                self._enqueue_step(commit)
            caller.wait_stream(stream)
            self.graphs[commit] = graph
        graph.replay()
        self._draft_ready.record()
        self._queued_taps = None
        drafter._end = end
        if end is not None:
            drafter.min_pos = max(drafter.min_pos, end - drafter.window)
        try:
            if on_queued is not None:
                on_queued()
        finally:
            self._draft_ready.synchronize()
        self.readout = self._step_readout
        return drafter._dspark_head.unpack_readout(self._step_readout)
