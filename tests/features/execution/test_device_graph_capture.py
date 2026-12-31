# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device tests of the serving graph/state ABI, independent of a large model."""

import pytest

from flagmega.serving.backends.artifact import ArtifactBackend
from flagmega.serving.core.tests import fixtures as serving_fixtures
from flagmega.serving.engine.text_engine import TextGenerationEngine


torch_model = serving_fixtures.torch_model


@pytest.mark.parametrize("cuda_graph", [False, True], ids=["eager", "graph"])
@pytest.mark.gpu
def test_device_graph_advances_state_and_reuses_prefix(torch_model, cuda_graph):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from flagmega.runtime.states import create_paged_attention_state
    device = "cuda:0"
    torch_model.device = device
    torch_model.create_state = lambda: create_paged_attention_state(torch_model.state_config, device=device)
    builtin = torch_model.result_kind == "logits_token_state"

    def create_outputs():
        logits = torch.empty((1, 16), device=device)
        return (logits, torch.empty((1, ), dtype=torch.int32, device=device)) if builtin else logits

    torch_model.create_outputs = create_outputs

    def run_into(logits, *args):
        token, inputs, state = args if builtin else (None, *args)
        # Tensor-only state transitions are captured without a host .item().
        state.kv_caches.flatten().scatter_(0, state.seq_lens.long(), inputs.to(torch.bfloat16))
        state.seq_lens.add_(1)
        logits.zero_().scatter_(1, ((inputs + state.seq_lens) % 16).long().reshape(1, 1), 1)
        if token is not None:
            token.copy_(logits.argmax(-1))

    torch_model.run_into = run_into
    backend = ArtifactBackend(torch_model, cuda_graph=cuda_graph)
    try:
        engine = TextGenerationEngine(backend)
        first = engine.generate([1, 2], max_new_tokens=3)
        assert first.token_ids == (4, 7, 11)
        assert backend.state.sequence_length == 4
        reused = engine.generate([1, 2, 4, 7, 3], max_new_tokens=2)
        assert reused.metrics.cached_tokens == 4
        engine.reset()
        fresh = engine.generate([1, 2, 4, 7, 3], max_new_tokens=2)
        assert reused.token_ids == fresh.token_ids
    finally:
        backend.close()


def _fake_accelerator_env(kind: str, stream_attr: str, graph_cls_name: str):
    from contextlib import contextmanager
    from types import SimpleNamespace

    events = []

    class FakeStream:
        def __init__(self, handle: int, device=None):
            setattr(self, stream_attr, handle)
            self.device = device
            self.record_event = lambda: None

        def wait_stream(self, other):
            events.append(("wait_stream", getattr(self, stream_attr), getattr(other, stream_attr)))

        def synchronize(self):
            events.append(("stream_sync", getattr(self, stream_attr)))

    class FakeGraph:
        def __init__(self, *, keep_graph: bool = False):
            self.keep_graph = keep_graph
            events.append(("graph_new", graph_cls_name, keep_graph))

        def replay(self):
            events.append(("replay", graph_cls_name))

    @contextmanager
    def device_ctx(dev):
        events.append(("device", dev))
        yield

    @contextmanager
    def stream_ctx(stream):
        events.append(("stream", getattr(stream, stream_attr)))
        yield

    @contextmanager
    def graph_ctx(graph, *, stream=None, **options):
        events.append(("capture_begin", graph_cls_name, getattr(stream, stream_attr), options))
        yield
        events.append(("capture_end", graph_cls_name))

    current = FakeStream(101, f"{kind}:0")
    next_handle = [202]

    def make_stream(device=None):
        handle = next_handle[0]
        next_handle[0] += 1
        return FakeStream(handle, device)

    namespace = SimpleNamespace(
        device=device_ctx,
        stream=stream_ctx,
        current_stream=lambda dev=None: current,
        Stream=make_stream,
        graph=graph_ctx,
        is_current_stream_capturing=lambda: False,
        synchronize=lambda dev=None: events.append(("device_sync", dev)),
        **{graph_cls_name: FakeGraph},
    )
    fake_torch = SimpleNamespace(
        Tensor=type("FakeTensor", (), {}),
        **{kind: namespace},
    )
    return fake_torch, FakeStream, events


@pytest.mark.parametrize(
    ("kind", "stream_attr", "graph_cls_name"),
    [
        ("npu", "npu_stream", "NPUGraph"),
        ("gcu", "gcu_stream", "GCUGraph"),
    ],
)
def test_call_graph_capture_replays_non_cuda_device_graphs(monkeypatch, kind, stream_attr, graph_cls_name):
    from collections import OrderedDict
    from threading import RLock

    from flagmega.runtime.programs.execution import call_graph_capture_impl as capture_mod
    from flagmega.runtime.programs.execution.call_graph_capture_impl import CallGraphCapture

    fake_torch, _, events = _fake_accelerator_env(kind, stream_attr, graph_cls_name)
    monkeypatch.setattr(capture_mod, "_torch", lambda: fake_torch)
    monkeypatch.delenv("FLAGMEGA_DISABLE_CUDA_GRAPH", raising=False)
    monkeypatch.delenv("FLAGMEGA_DISABLE_DEVICE_GRAPH", raising=False)

    class Harness(CallGraphCapture):
        def __init__(self):
            self._device = f"{kind}:0"
            self._step_graphs = OrderedDict()
            self._seen_step_graph_keys = OrderedDict()
            self._step_graph_stream = None
            self._step_graph_last_stream = None
            self._step_graph_lock = RLock()
            self._fixed_graph_stream = None
            self._graph_pool = None
            self.graph_replay_count = 0

        def _can_capture_backend(self):
            return True

        def _require_prepared(self):
            pass

        def _validate_external_arguments(self, arguments):
            pass

        def _materialize_dynamic_tensor_descriptors(self, arguments):
            return ()

        def _enqueue_external(self, arguments, *, stream=None, dynamic_descriptors=(), kernel_indices=None):
            events.append(("enqueue", stream, arguments))

    harness = Harness()
    # Step 1: warmup eager run (registers key).
    assert harness._replay_step_graph(("arg0",), None) is True
    assert harness.graph_replay_count == 0
    # Step 2: captures via NPUGraph / GCUGraph and replays once (zero torch.cuda!).
    assert harness._replay_step_graph(("arg0",), None) is True
    assert harness.graph_replay_count == 1
    # Step 3: hits cached device graph and replays directly without re-enqueuing.
    assert harness._replay_step_graph(("arg0",), None) is True
    assert harness.graph_replay_count == 2
    assert ("graph_new", graph_cls_name, False) in events
    assert ("capture_begin", graph_cls_name, 202, {}) in events
    assert events.count(("replay", graph_cls_name)) == 2
    assert len([e for e in events if e[0] == "enqueue"]) == 2
    harness._clear_step_graphs()
    assert ("device_sync", f"{kind}:0") in events
    assert not harness._step_graphs

    # Respects FLAGMEGA_DISABLE_DEVICE_GRAPH=1.
    monkeypatch.setenv("FLAGMEGA_DISABLE_DEVICE_GRAPH", "1")
    assert harness._replay_step_graph(("arg0",), None) is False


def test_runtime_hal_dispatches_without_vendor_hardcoding():
    from pathlib import Path

    from flagmega.runtime import hal
    from flagmega.runtime.hal import (
        ACCELERATOR_TYPES,
        AscendDeviceHal,
        EnflameDeviceHal,
        NvidiaDeviceHal,
        TsingmicroDeviceHal,
        accelerator_device_types,
        device_hal_for_type,
    )

    assert ACCELERATOR_TYPES == accelerator_device_types() == frozenset(
        {"cuda", "npu", "gcu", "txda"}
    )
    assert isinstance(device_hal_for_type("cuda"), NvidiaDeviceHal)
    assert isinstance(device_hal_for_type("npu"), AscendDeviceHal)
    assert isinstance(device_hal_for_type("gcu"), EnflameDeviceHal)
    assert isinstance(device_hal_for_type("txda"), TsingmicroDeviceHal)
    assert device_hal_for_type("cpu") is None
    assert not (Path(hal.__file__).resolve().parent.parent / "core" / "device_backend.py").exists()

    source = Path(hal.__file__).read_text(encoding="utf-8")
    for forbidden in ("torch_gcu", "torch_npu", "NPUGraph", "GCUGraph", "TORCH_GCU"):
        assert forbidden not in source


def test_cpp_runtime_shares_unified_step_graph_capture_for_dynamic_dims_and_cpp_programs(monkeypatch):
    from collections import OrderedDict
    from contextlib import contextmanager
    from threading import RLock
    from types import SimpleNamespace

    from flagmega.errors import RuntimeContractError
    from flagmega.runtime.backends.cpp import runtime as cpp_mod
    from flagmega.runtime.backends.cpp.runtime import CppCallGraphRuntime
    from flagmega.runtime.hal import NvidiaDeviceHal
    from flagmega.runtime.hal.base import BaseDeviceHal
    from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime
    from flagmega.runtime.programs.execution import call_graph_capture_impl as capture_mod

    # 1. Unified HAL capability & unified _launch_external ownership.
    assert CppCallGraphRuntime._launch_external is BaseCallGraphRuntime._launch_external
    assert NvidiaDeviceHal().supports_device_graph("cuda:0") is True
    assert BaseDeviceHal().supports_device_graph("cpu") is False

    # 2. Simulate accelerator capture lifecycle for C++ single-kernel dynamic dims & cpp_programs.
    fake_torch, FakeStream, events = _fake_accelerator_env("cuda", "cuda_stream", "CUDAGraph")
    capturing_state = {"active": False}

    class FakeTensor(fake_torch.Tensor):
        def __init__(self, ptr: int, shape: tuple[int, ...]):
            self._ptr = ptr
            self.dtype = "float32"
            self.shape = shape
            self._stride = (shape[1], 1) if len(shape) == 2 else (1,)

        def data_ptr(self) -> int:
            return self._ptr

        def stride(self) -> tuple[int, ...]:
            return self._stride

    fake_torch.Tensor = FakeTensor
    orig_graph_ctx = fake_torch.cuda.graph

    @contextmanager
    def tracked_graph_ctx(graph, *, stream=None, **options):
        capturing_state["active"] = True
        try:
            with orig_graph_ctx(graph, stream=stream, **options):
                yield
        finally:
            capturing_state["active"] = False

    fake_torch.cuda.graph = tracked_graph_ctx
    fake_torch.cuda.is_current_stream_capturing = lambda: capturing_state["active"]
    monkeypatch.setattr(capture_mod, "_torch", lambda: fake_torch)
    monkeypatch.setattr(cpp_mod, "is_capturing", lambda _t, _d: capturing_state["active"])
    monkeypatch.setattr(cpp_mod, "device_namespace", lambda _t, _d: fake_torch.cuda)
    monkeypatch.setattr(cpp_mod, "device_guard", lambda _t, _d: orig_graph_ctx.__wrapped__(None) if False else capture_mod.nullcontext())
    monkeypatch.setattr(cpp_mod, "stream_handle", lambda s: s.cuda_stream if hasattr(s, "cuda_stream") else int(s))
    monkeypatch.delenv("FLAGMEGA_DISABLE_CUDA_GRAPH", raising=False)
    monkeypatch.delenv("FLAGMEGA_DISABLE_DEVICE_GRAPH", raising=False)

    # 2a. C++ single-kernel with dynamic runtime_dims + fixed graph stream.
    launched = []

    class FakeLib:
        def launch(self, ptrs, stream, *, scratch=0, runtime_dims=()):
            launched.append((ptrs, stream, scratch, runtime_dims, capturing_state["active"]))

    rt = CppCallGraphRuntime.__new__(CppCallGraphRuntime)
    rt._device = "cuda:0"
    rt.hal = NvidiaDeviceHal()
    rt._hal_launcher = None
    rt.codegen = {"symbol": "main"}
    rt.runtime_binding = {"pools": []}
    rt._pool_values = {}
    rt._runtime_dim_names = ("tokens",)
    rt._fixed_graph_stream = FakeStream(505, "cuda:0")
    rt._graph_pool = None
    rt._step_graphs = OrderedDict()
    rt._seen_step_graph_keys = OrderedDict()
    rt._step_graph_stream = None
    rt._step_graph_last_stream = None
    rt._step_graph_lock = RLock()
    rt.graph_replay_count = 0
    rt._prepared = ()
    rt._execution_extension = None
    rt._function_offset_affine = ()
    rt._dynamic_descriptor_indices = ()
    rt._cpp_scratch = None
    rt._cpp_program_frame = None
    rt._cpp_library = lambda: FakeLib()
    rt._require_prepared = lambda: None
    rt._validate_external_arguments = lambda args: {"tokens": args[0].shape[0]}
    rt._active_extension = lambda: None
    rt._step_graph_compatible = rt._cpp_step_graph_compatible(multi_program=False)
    assert rt._step_graph_compatible is True

    # Two distinct dynamic shapes capture two distinct graphs and replay cleanly on repeat.
    t2 = FakeTensor(1000, (2, 4))
    t5 = FakeTensor(1000, (5, 4))
    rt._launch_external((t2,))  # warmup eager
    rt._launch_external((t2,))  # managed capture + replay
    rt._launch_external((t2,))  # cached replay (no extra launch)
    rt._launch_external((t5,))  # warmup eager for tokens=5
    rt._launch_external((t5,))  # managed capture + replay for tokens=5
    rt._launch_external((t5,))  # cached replay for tokens=5
    assert rt.graph_replay_count == 4
    assert len(rt._step_graphs) == 2
    assert [entry[3] for entry in launched] == [(2,), (2,), (5,), (5,)]
    assert [entry[4] for entry in launched] == [False, True, False, True]

    # Raw unmanaged capture around dynamic dims is still rejected safely.
    capturing_state["active"] = True
    try:
        with pytest.raises(RuntimeContractError, match="Native runtime dimensions require an eager launch"):
            rt._launch_prepared((t2,))
    finally:
        capturing_state["active"] = False

    # 2b. C++ multi-program cpp_programs captures per-graph CppProgramFrame and retires on clear/eviction.
    retired_frames = []

    class FakeCppFrame:
        def __init__(self, library, roots, *, device, scratch=0, scratch_bytes=0):
            self.library = library
            self.roots = roots
            self.device = device
            self.scratch = scratch
            self.scratch_bytes = scratch_bytes
            self.pending = False
            self.captured = False

        def bind(self, roots):
            self.roots = roots

        def enqueue(self, stream, *, capturing=False):
            self.pending = True
            self.captured |= capturing

        def complete(self, wait, *, graph_released=False):
            wait()
            assert graph_released is True
            self.pending = self.captured = False
            retired_frames.append(self)

    fake_prog_lib = SimpleNamespace(counter_epoch_plan=None, profile=None)
    prog_rt = CppCallGraphRuntime.__new__(CppCallGraphRuntime)
    prog_rt._device = "cuda:0"
    prog_rt.hal = NvidiaDeviceHal()
    prog_rt._hal_launcher = None
    prog_rt.codegen = {"symbol": "main", "cpp_programs": {"entries": []}}
    prog_rt.runtime_binding = {"pools": []}
    prog_rt._pool_values = {}
    prog_rt._runtime_dim_names = ()
    prog_rt._fixed_graph_stream = None  # No fixed stream needed for static multi-program!
    prog_rt._graph_pool = None
    prog_rt._step_graphs = OrderedDict()
    prog_rt._seen_step_graph_keys = OrderedDict()
    prog_rt._step_graph_stream = None
    prog_rt._step_graph_last_stream = None
    prog_rt._step_graph_lock = RLock()
    prog_rt.graph_replay_count = 0
    prog_rt._prepared = ()
    prog_rt._execution_extension = None
    prog_rt._function_offset_affine = ()
    prog_rt._dynamic_descriptor_indices = ()
    prog_rt._cpp_program_frame = FakeCppFrame(fake_prog_lib, (), device=0)
    prog_rt._require_prepared = lambda: None
    prog_rt._validate_external_arguments = lambda _args: {}
    prog_rt._active_extension = lambda: None
    prog_rt._step_graph_compatible = prog_rt._cpp_step_graph_compatible(multi_program=True)
    assert prog_rt._step_graph_compatible is True

    monkeypatch.setattr(cpp_mod, "_cpp_program_stream", lambda _t, _d, s: capture_mod.nullcontext(s))
    prog_arg = FakeTensor(2000, (1, 4))
    prog_rt._launch_external((prog_arg,))  # warmup eager on base frame
    prog_rt._launch_external((prog_arg,))  # managed capture allocates per-graph FakeCppFrame
    prog_rt._launch_external((prog_arg,))  # cached replay
    assert prog_rt.graph_replay_count == 2
    assert len(prog_rt._step_graphs) == 1
    captured_entry = next(iter(prog_rt._step_graphs.values()))
    assert isinstance(captured_entry.native_graph, FakeCppFrame)
    assert captured_entry.native_graph is not prog_rt._cpp_program_frame
    assert captured_entry.native_graph.captured is True

    prog_rt._clear_step_graphs()
    assert retired_frames == [captured_entry.native_graph]
    assert captured_entry.native_graph.captured is False
    assert captured_entry.native_graph.pending is False
