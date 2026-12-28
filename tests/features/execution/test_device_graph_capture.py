# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device tests of the serving graph/state ABI, independent of a large model."""

import pytest

from flagmega.serving.backends.artifact import ArtifactBackend
from flagmega.serving.engine.text_engine import TextGenerationEngine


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
        accelerator_device_types,
        device_hal_for_type,
    )

    assert ACCELERATOR_TYPES == accelerator_device_types() == frozenset({"cuda", "npu", "gcu"})
    assert isinstance(device_hal_for_type("cuda"), NvidiaDeviceHal)
    assert isinstance(device_hal_for_type("npu"), AscendDeviceHal)
    assert isinstance(device_hal_for_type("gcu"), EnflameDeviceHal)
    assert device_hal_for_type("cpu") is None
    assert not (Path(hal.__file__).resolve().parent.parent / "core" / "device_backend.py").exists()

    source = Path(hal.__file__).read_text(encoding="utf-8")
    for forbidden in ("torch_gcu", "torch_npu", "NPUGraph", "GCUGraph", "TORCH_GCU"):
        assert forbidden not in source
