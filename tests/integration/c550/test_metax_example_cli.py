# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the MetaX C550 Qwen3 example CLI (examples/02-qwen3-1.7b/metax-c550-bf16/run.py)."""
from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
from pathlib import Path

import pytest

from flagmega import Compiler, CompileOptions, ir
from flagmega.ir.ops.core import construction_scope
from flagmega.selection import emit_plan, override_plan
from flagmega.targets.metax import MetaxC550Options

_REPO_ROOT = Path(__file__).resolve().parents[3]
_RUN_PY = _REPO_ROOT / "examples" / "02-qwen3-1.7b" / "metax-c550-bf16" / "run.py"


def _load_example_module():
    spec = importlib.util.spec_from_file_location("metax_c550_example_run", _RUN_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_tiny_add_imported(width: int = 1024):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    tensor = ir.tensor_type("bfloat16", (1, width))
    x = builder.var("x", tensor, id="x")
    y = builder.var("y", tensor, id="y")
    with construction_scope(builder):
        a = ir.F.math.add(x, y, name="add0")
        c = ir.F.math.add(a, y, name="add1")
    builder.function("main", (x, y), (c,))
    return replace(
        builder.build(entry="main"),
        metadata={"floating_point_contract": "strict"},
    )


def test_example_cli_flags_and_validation(tmp_path):
    mod = _load_example_module()
    args = ['--checkpoint', str(tmp_path), '--work-dir', str(tmp_path / 'w')]
    parser = mod.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(args)
    args += ['--preset', 'ordinary-fast']
    assert parser.parse_args(args).launch_mode == 'graph'
    assert parser.parse_args([*args, '--launch-mode', 'prebound']).launch_mode == 'prebound'
    for invalid in (['--launch-mode', 'eager'], ['--metax-block-local-regions'], ['--graph']):
        with pytest.raises(SystemExit):
            parser.parse_args([*args, *invalid])
    with pytest.raises(SystemExit, match='--decode-steps must be'):
        mod.main([*args, '--decode-steps', '-1'])
    with pytest.raises(SystemExit, match='--timing-trials requires'):
        mod.main([*args, '--decode-steps', '0', '--timing-trials', '2'])


def test_example_preset_will_not_fall_back_to_stock():
    from flagmega.errors import CodegenError

    mod = _load_example_module()
    imported = _build_tiny_add_imported()
    stock = CompileOptions(target='metax-c550', codegen_backend='triton')
    assert mod._summarize_package(mod.compile_module(imported, stock))['cooperative_specs'] == 0
    for mode in ('graph', 'prebound'):
        opts = replace(stock, target_options=MetaxC550Options(mode=mode))
        with pytest.raises(CodegenError, match='No strictly proved ordinary scalar rematerialization boundary'):
            mod.compile_module(imported, opts)


def test_example_prebound_replay_binds_once_on_cpu_double(monkeypatch, tmp_path):
    """Verify --launch-mode prebound binds exactly once after prepare and invokes bound callable."""
    import contextlib
    import sys
    import types
    import numpy as np

    mod = _load_example_module()

    class _FakeTensor:
        def __init__(self, arr):
            self.arr = np.array(arr)
            self.shape = self.arr.shape
            self.dtype = self.arr.dtype

        def zero_(self):
            self.arr.fill(0)
            return self

        def fill_(self, v):
            self.arr.fill(v)
            return self

        def copy_(self, other):
            self.arr[...] = other.arr
            return self

        def reshape(self, *shape):
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = tuple(shape[0])
            return _FakeTensor(self.arr.reshape(shape))

        def to(self, dtype):
            return _FakeTensor(self.arr.astype(dtype))

        def item(self):
            return self.arr.reshape(-1)[0].item()

        def cpu(self):
            return self

        def contiguous(self):
            return self

        def view(self, _dtype):
            return self

        def numpy(self):
            return self.arr

        def all(self):
            return _FakeTensor([bool(np.all(self.arr))])

    class _FakeStream:
        cuda_stream = 12345

        def synchronize(self):
            pass

    class _FakeCuda:
        @staticmethod
        def Stream(device=None):
            return _FakeStream()

        @staticmethod
        @contextlib.contextmanager
        def stream(_s):
            yield

    fake_torch = types.ModuleType("torch")
    fake_torch.int32 = np.int32
    fake_torch.uint8 = np.uint8
    fake_torch.cuda = _FakeCuda()
    fake_torch.tensor = lambda data, dtype=None, device=None: _FakeTensor(np.array(data, dtype=dtype))
    fake_torch.arange = lambda n, dtype=None, device=None: _FakeTensor(np.arange(n, dtype=dtype))
    fake_torch.isfinite = lambda t: _FakeTensor(np.isfinite(t.arr))

    events = []

    class _FakeState:
        def __init__(self):
            self.kv_caches = _FakeTensor(np.zeros((4,), dtype=np.float32))
            self.seq_lens = _FakeTensor(np.zeros((1,), dtype=np.int32))
            self.slot_mapping = _FakeTensor(np.zeros((1,), dtype=np.int32))
            self.query_start_loc = _FakeTensor(np.zeros((2,), dtype=np.int32))
            self.block_table = _FakeTensor(np.zeros((1, 16), dtype=np.int32))

    class _FakeRuntime:
        def __init__(self):
            self._metax_no_graph_regions = {"regions": [{"id": 0}, {"id": 1}]}
            self._pool_values = {"workspace": _FakeTensor(np.zeros((8,), dtype=np.uint8))}
            self.bind_calls = 0
            self.bound_invocations = 0
            self.run_into_calls = 0
            self.closed = False

        def create_state(self):
            return _FakeState()

        def create_outputs(self):
            return _FakeTensor(np.ones((4,), dtype=np.float32)), _FakeTensor(np.array([7], dtype=np.int32))

        def prepare(self, *_a, **_kw):
            events.append("prepare")

        def bind_metax_replay(self, logits, next_token, input_ids, state):
            self.bind_calls += 1
            events.append("bind")

            def _call():
                self.bound_invocations += 1
                state.seq_lens.arr[0] += 1
                state.slot_mapping.arr[0] = state.seq_lens.arr[0] - 1
                next_token.arr[0] = 7 + int(state.seq_lens.arr[0])

            return _call

        def run_into(self, *_a, **_kw):
            self.run_into_calls += 1

        def close(self):
            self.closed = True

    fake_rt = _FakeRuntime()
    fake_runtime_mod = types.ModuleType("flagmega.runtime")
    fake_runtime_mod.load = lambda _art, device=None: fake_rt

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "flagmega.runtime", fake_runtime_mod)

    with pytest.raises(RuntimeError, match='does not match'):
        mod._run_device(tmp_path, device='cuda:0', prompt_ids=[1], decode_steps=0,
                        mode='graph', timing_trials=0, num_blocks=16)
    assert fake_rt.closed and not events
    fake_rt.closed = False
    fake_rt._metax_no_graph_regions = None
    with pytest.raises(RuntimeError, match='does not match'):
        mod._run_device(tmp_path, device='cuda:0', prompt_ids=[1], decode_steps=0,
                        mode='prebound', timing_trials=0, num_blocks=16)
    assert fake_rt.closed and not events
    fake_rt.closed = False
    fake_rt._metax_no_graph_regions = {'regions': [{'id': 0}, {'id': 1}]}

    out = mod._run_device(
        tmp_path,
        device="cuda:0",
        prompt_ids=[1, 2],
        decode_steps=3,
        mode="prebound",
        timing_trials=2,
        num_blocks=16,
    )
    assert events == ["prepare", "bind"]
    assert fake_rt.bind_calls == 1
    assert fake_rt.run_into_calls == 0
    # 1 correctness (2 prefill + 3 decode) + 3 timing runs (1 warm + 2 measured) * (2 + 3) = 20
    assert fake_rt.bound_invocations == 20
    assert fake_rt.closed is True
    assert "prebound_typed_ordinary" in out
    assert out["prebound_typed_ordinary"]["prebound_typed_ordinary"] is True
    assert len(out["prebound_typed_ordinary"]["trials_ms_per_token"]) == 2


def test_example_no_graph_regions_tiny_compile_and_summary():
    mod = _load_example_module()
    # Width 128 on 4x8 mesh creates a real cross-block boundary -> 2 host regions.
    imported = _build_tiny_add_imported(width=128)
    opts = CompileOptions(
        target="metax-c550",
        codegen_backend="triton",
    )
    compiled = mod.compile_module(imported, opts)
    compiled = replace(compiled, metadata={**compiled.metadata, 'metax_no_graph_regions': True})
    assert compiled.stage == "bufferized_tir"
    summary = mod._summarize_package(compiled)
    assert summary["execution_path"] == "ordinary-no-graph-regions"
    assert summary["host_regions"] >= 2
    assert summary["physical_launches"] == summary["specs"] >= 2
    assert summary["cooperative_specs"] == 0


def test_example_compile_module_with_json_and_py_distribution_plan(tmp_path):
    mod = _load_example_module()
    imported = _build_tiny_add_imported(width=1024)
    opts = CompileOptions(
        target="metax-c550",
        codegen_backend="triton",

    )

    # First propose distribution to get real point_id and valid candidate_id.
    proposed = Compiler(opts).compile(imported, stop_after="propose-distribution").module
    assert proposed.selection_points
    pt = proposed.selection_points[0]
    cand = pt.candidates[0]

    # 1. JSON [point_id, candidate_id] pair format
    json_plan = tmp_path / "plan.json"
    json_plan.write_text(json.dumps([[pt.id, cand.id]]), encoding="utf-8")
    compiled_json = mod.compile_module(imported, opts, distribution_plan_path=json_plan)
    assert compiled_json.stage == "bufferized_tir"
    summary = mod._summarize_package(compiled_json)
    assert summary["execution_path"] == "ordinary-host-plan"
    assert summary["cooperative_specs"] == 0

    # 2. Official Python SelectionPlan checkpoint via load_plan
    py_plan = tmp_path / "plan.py"
    emit_plan(override_plan(proposed, [(pt.id, cand.id)]), py_plan)
    compiled_py = mod.compile_module(imported, opts, distribution_plan_path=py_plan)
    assert compiled_py.stage == "bufferized_tir"
    summary_py = mod._summarize_package(compiled_py)
    assert summary_py["specs"] == summary["specs"]
    assert summary_py["grids"] == summary["grids"]
    assert compiled_py.selection_map[pt.id].candidate_id == cand.id

    # 3. Invalid candidate is rejected fail-closed
    bad_plan = tmp_path / "bad.json"
    bad_plan.write_text(json.dumps([[pt.id, "nonexistent_candidate_id"]]), encoding="utf-8")
    with pytest.raises(ValueError, match="not valid"):
        mod.compile_module(imported, opts, distribution_plan_path=bad_plan)
