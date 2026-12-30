# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Batch-one Pi0.5 serving with pinned staging and one CUDA graph per pipeline."""

import json
import os
import threading
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from safetensors.torch import load_file

from flagmega.runtime import load

WORK_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = WORK_DIR / ".local/cache/cache"
REFERENCE_DIR = WORK_DIR / ".local/sota-reference"
CHECKPOINT = Path(os.environ["PI0P5_CHECKPOINT"]) if "PI0P5_CHECKPOINT" in os.environ else None
STAGES = ("h2d_patch", "prefix", "expert_10x", "post_d2h")
LAYERS = 18
STEP0_RELEASE = "row_normalize"
PREFIX_STREAM_PRIORITY = 0
EXPERT_STREAM_PRIORITY = -1


def rotary_table(first, length, device):
    exponent = -torch.arange(0, 256, 2, dtype=torch.float64, device=device) / 256
    angles = (torch.arange(first, first + length, dtype=torch.float64, device=device)[:, None]
              * (1e4 ** exponent)).float()
    return torch.stack((angles.cos(), angles.sin()), dim=1)


def patch_pixels(images):
    pixels = images.float().div_(127.5).sub_(1.0)
    return pixels.view(2, 16, 14, 16, 14, 3).permute(0, 1, 3, 5, 2, 4).reshape(512, 588).bfloat16()


@triton.jit
def _patch_pixels_u8(images, patches):
    patch = tl.program_id(0)
    element = tl.arange(0, 1024)
    image = patch // 256
    y = (patch // 16) % 16 * 14 + element // 14 % 14
    x = patch % 16 * 14 + element % 14
    channel = element // 196
    valid = element < 588
    value = tl.load(images + ((image * 224 + y) * 224 + x) * 3 + channel, valid, 0)
    pixels = value.to(tl.float32) * (1.0 / 127.5) - 1.0
    tl.store(patches + patch * 588 + element, pixels.to(tl.bfloat16), valid)


@triton.jit
def _unnorm_actions_70(x, action_range, low, output, ROW_STRIDE: tl.constexpr):
    element = tl.arange(0, 128)
    column = element % 7
    value = tl.load(x + element // 7 * ROW_STRIDE + column, element < 70, 0)
    shifted = (value + 1.0).to(value.dtype)
    scaled = (shifted * 0.5).to(value.dtype)
    actions = scaled * tl.load(action_range + column) + tl.load(low + column)
    tl.store(output + element, actions, element < 70)


class _Prepared:
    """Bind positional tensors to the public prepare ABI, including raw multi-output entries."""

    def __init__(self, runtime, inputs, *, outputs=None):
        self.runtime = runtime
        self.tensor_entry = hasattr(runtime, "create_outputs")
        self.function = runtime.buffer_plan.function_map[runtime.ir_module.entry]
        self.slots = tuple(slot["buffer"] for slot in runtime.prepare_arguments)
        if self.tensor_entry:
            self.outputs = (runtime.create_outputs(),)
            runtime.prepare(*inputs, output=self.outputs[0])
        else:
            plan = runtime.buffer_plan.buffer_map
            self.outputs = outputs if outputs is not None else tuple(
                torch.empty(plan[key].shape, dtype=getattr(torch, plan[key].dtype.value), device=inputs[0].device)
                for _, (key,) in self.function.outputs
            )
            runtime.prepare(*self.arguments(inputs, self.outputs))

    def arguments(self, inputs, outputs, *, external=False):
        values = {key: value for (_, (key,)), value in zip(self.function.parameters, inputs, strict=True)}
        if external or not self.tensor_entry:
            values.update((key, value) for (_, (key,)), value in zip(self.function.outputs, outputs, strict=True))
        slots = (slot["buffer"] for slot in self.runtime.external_arguments) if external else self.slots
        return tuple(values[slot] for slot in slots)

    def run(self, inputs, outputs):
        if self.tensor_entry:
            self.runtime.run_into(outputs[0], *inputs)
        else:
            self.runtime.run_into(*self.arguments(inputs, outputs))

    def profile_input(self, inputs):
        return {
            slot: tensor.detach().cpu()
            for slot, tensor in zip(self.slots, self.arguments(inputs, self.outputs), strict=True)
        }


def _step0_schedule(prefix, expert, *, release=STEP0_RELEASE):
    prefix_kernels = prefix.codegen["kernels"]
    expert_kernels = expert.codegen["kernels"]
    prefix_families = {e["call"]: e["family"] for e in prefix.codegen["entry_events"] if "family" in e}
    expert_calls = {e["call"]: e for e in expert.codegen["entry_events"] if "family" in e}
    qkv_families = {"nvfp4_dot_scaled_qkv", "nvfp4_qkv"}
    release_families = {release, "norm_quantize_nvfp4", "rms_norm_cast", "rms_norm"}
    gqa_families = {"expert_split_kv_gqa_partials", "split_kv_fp8_gqa"}
    prefix_writers = {}
    if not any(program.get("external_writes") for program in prefix_kernels):
        from flagmega.abi.programs.dependencies import verify_program_dependencies

        chained = [
            {
                "symbol": program["symbol"],
                "calls": program["calls"],
                "depends_on": [] if i == 0 else [prefix_kernels[i - 1]["symbol"]],
            }
            for i, program in enumerate(prefix_kernels)
        ]
        computed_writes = verify_program_dependencies(
            prefix.ir_module, chained, prefix.codegen["runtime_binding"],
        )
    else:
        computed_writes = None
    for index, program in enumerate(prefix_kernels):
        writes = (
            computed_writes[program["symbol"]]
            if computed_writes is not None
            else program.get("external_writes", ())
        )
        for slot in writes:
            if slot in prefix_writers or not any(
                prefix_families.get(call) in qkv_families for call in program["calls"]
            ):
                raise ValueError("Each prefix KV output must be written directly by its QKV program")
            prefix_writers[slot] = index + 1

    function = prefix.buffer_plan.function_map[prefix.ir_module.entry]
    slots = {edge["buffer"]: i for i, edge in enumerate(prefix.external_arguments)}
    if any(slots[key] not in prefix_writers for _, (key,) in function.outputs):
        raise ValueError("Prefix KV outputs must be written directly by per-layer QKV programs")
    ends = tuple(prefix_writers[slots[key]] for _, (key,) in function.outputs)
    prefix_ends = ends[:LAYERS]
    if (prefix_ends != ends[LAYERS:] or sorted(set(prefix_ends)) != list(prefix_ends)
            or prefix_ends[-1] != len(prefix_kernels)):
        raise ValueError("Expected one ordered language QKV program per layer, ending at layer 17")
    releases = []
    for start, stop in zip(prefix_ends[:-1], prefix_ends[1:], strict=True):
        matches = [
            index for index in range(start, stop - 1)
            if any(prefix_families.get(call) in release_families for call in prefix_kernels[index]["calls"])
        ]
        if not matches:
            raise ValueError(f"Expected at least one {release} program between consecutive language QKV writers")
        releases.append(matches[0])

    expert_starts = []
    seen_expert_calls = set()
    for index, program in enumerate(expert_kernels):
        if program.get("native_phase") not in (None, "partials"):
            continue
        for call in program["calls"]:
            if call in seen_expert_calls:
                continue
            event = expert_calls.get(call)
            if event is None:
                continue
            arguments = set(event.get("arguments", "").split(", "))
            if arguments.intersection(("expert_prefix_k", "expert_prefix_v")):
                if event["family"] not in gqa_families:
                    raise ValueError("Expected expert KV reads only in split GQA partials")
                seen_expert_calls.add(call)
                expert_starts.append(index)
    if len(expert_starts) != LAYERS or sorted(set(expert_starts)) != expert_starts or expert_starts[0] == 0:
        raise ValueError("Expected an expert prologue and one ordered GQA partials program per layer")
    vision_tail = next(
        (index for index in range(prefix_ends[0])
         if any(prefix_families.get(call) in ("append_scaled_embedding", "concat")
                for call in prefix_kernels[index]["calls"])),
        0,
    )
    return vision_tail, (*releases, prefix_ends[-1]), (*expert_starts, len(expert_kernels))


@contextmanager
def _disable_nested_graphs():
    key = "FLAGMEGA_DISABLE_CUDA_GRAPH"
    previous = os.environ.get(key)
    os.environ[key] = "1"
    try:
        yield
    finally:
        if previous is None:
            del os.environ[key]
        else:
            os.environ[key] = previous


class Pi0p5Pipeline:
    """Serve Pi0.5 in a CUDA graph. Each infer call returns an owned FP32 action array."""

    def __init__(self, suite, *, eager=False, profile=False, device="cuda:0", verified=False, overlap=None,
                 step0_release=STEP0_RELEASE, prefix_stream_priority=PREFIX_STREAM_PRIORITY,
                 expert_stream_priority=EXPERT_STREAM_PRIORITY):
        """Reuse verification only when the caller verified the pinned suite in this run."""
        suite = json.loads((Path(suite) / "suite.json").read_text()) if not isinstance(suite, dict) else suite
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.device, priority=prefix_stream_priority)
        self.events = []
        self._infer_lock = threading.Lock()
        self._overlap_ready = False
        self._serial_graph = None
        self._overlap_graph = None
        self._replay_serial = None
        self._replay_overlap = None
        if profile:
            self.enable_stage_profiling()
        self.eager = eager
        self._stack = ExitStack()
        try:
            with torch.inference_mode(), torch.cuda.stream(self.stream):
                self._prepare(suite, verified, overlap, step0_release, expert_stream_priority)
        except BaseException:
            self._stack.close()
            raise

    def _prepare(self, suite, verified, overlap, step0_release, expert_stream_priority):
        from safetensors import safe_open

        self._default_stream = torch.cuda.default_stream(self.device)
        checkpoint = Path(suite["checkpoint"])
        preprocess = checkpoint / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
        stats = load_file(preprocess, device=str(self.device))
        self.low = stats["action.q01"].float().reshape(7)
        self.action_range = stats["action.q99"].float().reshape(7) - self.low + 1e-6
        ids = suite["prompt_ids"]
        self.ids = torch.tensor(ids, dtype=torch.int32, device=self.device)
        rows = 512 + len(ids)
        self.prefix_rope = rotary_table(0, rows, self.device)
        self.expert_rope = rotary_table(rows, 10, self.device)
        with safe_open(checkpoint / "model.safetensors", framework="pt") as weights:
            self.adarms = weights.get_tensor("adarms_steps").to(self.device, dtype=torch.bfloat16)
        self.host_images = torch.zeros((2, 224, 224, 3), dtype=torch.uint8, pin_memory=True)
        self.host_noise = torch.zeros((10, 32), dtype=torch.float32, pin_memory=True)
        self.host_actions = torch.empty((10, 7), dtype=torch.float32, pin_memory=True)
        self.actions = torch.empty_like(self.host_actions, device=self.device)
        self._host_images_np = self.host_images.numpy()
        self._host_noise_np = self.host_noise.numpy()
        self._host_actions_np = self.host_actions.numpy()
        self.images = torch.empty_like(self.host_images, device=self.device)
        self.patch = torch.zeros((512, 588), device=self.device, dtype=torch.bfloat16)
        self.noise = torch.zeros_like(self.host_noise, device=self.device)
        prefix = self._stack.enter_context(load(suite["artifacts"]["pi0p5_prefix"]["path"], trust_verified=verified))
        expert = self._stack.enter_context(load(suite["artifacts"]["pi0p5_expert"]["path"], trust_verified=verified))
        for runtime in (prefix, expert):
            runtime.load(str(self.device))
        self.prefix_inputs = (self.patch, self.ids, self.prefix_rope)
        prefix_function = prefix.buffer_plan.function_map[prefix.ir_module.entry]
        self.layered_prefix = len(prefix_function.outputs) == 2 * LAYERS
        self.overlap = self.layered_prefix if overlap is None else overlap
        if self.overlap and not self.layered_prefix:
            raise ValueError("Overlap requires a suite with per-layer prefix outputs")
        if self.layered_prefix:
            self.prefix_k, self.prefix_v = (
                torch.empty((LAYERS, rows, 1, 256), dtype=getattr(torch, prefix.buffer_plan.buffer_map[key].dtype.value),
                            device=self.device) for _, (key,) in prefix_function.outputs[::LAYERS]
            )
            outputs = (*self.prefix_k.unbind(), *self.prefix_v.unbind())
        else:
            outputs = None
        self.prefix = _Prepared(prefix, self.prefix_inputs, outputs=outputs)
        if outputs is None:
            self.prefix_k, self.prefix_v = self.prefix.outputs
        self.expert = _Prepared(expert, self._expert_inputs(self.noise, 0))
        self.next_actions = (self.expert.outputs[0], torch.empty_like(self.expert.outputs[0]))
        if self.layered_prefix:
            try:
                self.vision_tail, self.prefix_ends, self.expert_bounds = _step0_schedule(
                    prefix, expert, release=step0_release)
                self.ev_start = torch.cuda.Event()
                self.expert_stream = torch.cuda.Stream(device=self.device, priority=expert_stream_priority)
                self.ev_kv_ready = tuple(torch.cuda.Event() for _ in range(LAYERS))
                self.ev_step0_done = torch.cuda.Event()
                self._overlap_ready = True
            except ValueError:
                if overlap is True:
                    raise
                self.overlap = False
                self._overlap_ready = False

    def _expert_inputs(self, x, step):
        return (x, self.adarms[step], self.expert_rope, self.prefix_k, self.prefix_v)

    def _overlap_step0(self):
        prefix_args = self.prefix.arguments(self.prefix_inputs, self.prefix.outputs, external=True)
        expert_args = self.expert.arguments(self._expert_inputs(self.noise, 0), self.expert.outputs, external=True)
        run_prefix = self.prefix.runtime.run_range
        run_expert = self.expert.runtime.run_range
        begin = self.vision_tail
        if begin:
            run_prefix(0, begin, *prefix_args, stream=self.stream)
        with torch.cuda.stream(self.expert_stream):
            self.expert_stream.wait_event(self.ev_start)
            self.noise.copy_(self.host_noise, non_blocking=True)
            run_expert(0, self.expert_bounds[0], *expert_args, stream=self.expert_stream)
        for layer, (end, ready) in enumerate(zip(self.prefix_ends, self.ev_kv_ready, strict=True)):
            run_prefix(begin, end, *prefix_args, stream=self.stream)
            ready.record(self.stream)
            begin = end
            with torch.cuda.stream(self.expert_stream):
                self.expert_stream.wait_event(ready)
                run_expert(self.expert_bounds[layer], self.expert_bounds[layer + 1], *expert_args,
                           stream=self.expert_stream)
        self.ev_step0_done.record(self.expert_stream)
        self.stream.wait_event(self.ev_step0_done)

    def _mark(self, i):
        if self.events:
            self.events[i].record(self.stream)

    def _enqueue(self, overlap):
        self._mark(0)
        if overlap:
            self.ev_start.record(self.stream)
        self.images.copy_(self.host_images, non_blocking=True)
        if not overlap:
            self.noise.copy_(self.host_noise, non_blocking=True)
        _patch_pixels_u8[(512,)](self.images, self.patch, enable_fp_fusion=False)
        self._mark(1)
        if overlap:
            self._overlap_step0()
            x = self.next_actions[0]
        else:
            self.prefix.run(self.prefix_inputs, self.prefix.outputs)
            x = self.noise
        self._mark(2)
        for step in range(int(overlap), 10):
            out = self.next_actions[step % 2]
            self.expert.run(self._expert_inputs(x, step), (out,))
            x = out
        self._mark(3)
        _unnorm_actions_70[(1,)](x, self.action_range, self.low, self.actions, x.stride(0),
                                num_warps=2, enable_fp_fusion=False)
        self.host_actions.copy_(self.actions, non_blocking=True)
        self._mark(4)

    def _capture(self, overlap):
        with torch.cuda.stream(self.stream), _disable_nested_graphs():
            self._enqueue(overlap)
            self.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                self._enqueue(overlap)
        replay = graph.replay
        if overlap:
            self._overlap_graph = graph
            self._replay_overlap = replay
        else:
            self._serial_graph = graph
            self._replay_serial = replay
        return replay

    @torch.inference_mode()
    def infer(self, observation, *, noise=None, overlap=None):
        overlap = self.overlap if overlap is None else overlap
        if overlap and not self._overlap_ready:
            raise ValueError("Overlap requires a verified per-layer schedule and overlap events")
        image = observation["image"]
        wrist_image = observation["wrist_image"]
        if image.shape != (224, 224, 3) or image.dtype != np.uint8:
            raise ValueError("Expected uint8 [224,224,3] for 'image'")
        if wrist_image.shape != (224, 224, 3) or wrist_image.dtype != np.uint8:
            raise ValueError("Expected uint8 [224,224,3] for 'wrist_image'")
        if noise is not None:
            value = np.asarray(noise)
            if value.shape != (10, 32) or value.dtype != np.float32:
                raise ValueError("Expected float32 [10,32] noise")
        else:
            value = None
        with self._infer_lock:
            np.copyto(self._host_images_np[0], image)
            np.copyto(self._host_images_np[1], wrist_image)
            if value is None:
                self.host_noise.normal_()
            else:
                np.copyto(self._host_noise_np, value)
            if self.eager:
                with torch.cuda.stream(self.stream):
                    with _disable_nested_graphs():
                        self._enqueue(overlap)
                self.stream.synchronize()
            else:
                replay = self._replay_overlap if overlap else self._replay_serial
                if replay is None:
                    replay = self._capture(overlap)
                # PyTorch replays on the caller's current stream. Reuse its wrapper
                # when the caller is on the default stream.
                replay_stream = self._default_stream
                stream_id, index, kind = torch._C._cuda_getCurrentStream(replay_stream.device_index)
                if stream_id != replay_stream.stream_id:
                    replay_stream = torch.cuda.Stream(stream_id=stream_id, device_index=index, device_type=kind)
                replay()
                replay_stream.synchronize()
            return {"actions": self._host_actions_np.copy()}

    def enable_stage_profiling(self):
        """Recapture with CUDA timing events while keeping the same prepared artifacts."""
        self._clear_graphs()
        self.events = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(len(STAGES) + 1)]

    def stage_ms(self):
        if not self.events:
            raise RuntimeError("Stage timing requires profile=True")
        return {name: self.events[i].elapsed_time(self.events[i + 1]) for i, name in enumerate(STAGES)}

    def profile_inputs(self):
        return self.prefix.profile_input(self.prefix_inputs), self.expert.profile_input(
            self._expert_inputs(self.noise, 0)
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stream.synchronize()
        self._clear_graphs()
        return self._stack.__exit__(*exc)

    def _clear_graphs(self):
        self._replay_serial = None
        self._replay_overlap = None
        self._serial_graph = None
        self._overlap_graph = None
