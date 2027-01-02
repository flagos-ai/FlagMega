# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exclusive data ownership must not remove grid-barrier participants."""

from tests.compiler_host import compiler_for_target

import os
import subprocess
import sys
from pathlib import Path

import pytest
from flagmega import ir as fm
from flagmega.compiler.core.codegen.triton.layout.distributed import _exclusive_participation_active
from tests.devices import require_nvidia_sm90


@pytest.mark.parametrize("barriers", [0, 1, 2])
@pytest.mark.parametrize(
    "levels,axes,expected",
    [
        ("bb", (0, 1), "True"),
        ("cbb", (1, 2), "True"),
        ("cbb", (0, 1, 2), "(shard_coord0 == 1)"),
        ("bdb", (0, 1, 2), "(shard_coord1 == 1)"),
    ],
)
def test_internal_grid_rendezvous_retains_every_block_in_selected_chips(barriers, levels, axes, expected):
    rank = len(levels)
    raw = {
        "facts": {"internal_grid_barriers": barriers},
        "inputs": [{
            "buffers": [{
                "abi": {
                    "distributed_type": {
                        "placement": {"hierarchy": (4, ) * rank, "hierarchy_levels": levels},
                        "exclusive": {"axes": axes, "owner_coordinates": (1, ) * len(axes)},
                    }
                }
            }]
        }],
    }
    actual = _exclusive_participation_active(raw)
    if barriers:
        assert actual == expected
    else:
        assert actual.count("== 1") == len(axes)


def _compile_cache_pipeline(directory, schedule):
    from dataclasses import replace

    from flagmega.artifacts import load_artifact, write_artifact
    from flagmega.compiler import Compiler
    from flagmega.compiler.core.evaluator import PagedAttentionStateConfig
    from flagmega.compiler.targets import NvidiaSm90Target

    mesh = fm.Placement((8, 16), "yx", "bb")
    config = PagedAttentionStateConfig(1, 1, 32)

    class Graph(fm.Module):

        def forward(self):
            kinds = {
                "q": fm.tensor_type("bfloat16", (1, 2, 16)),
                "c": fm.tensor_type("bfloat16", (1, 32)),
                "w": fm.tensor_type("bfloat16", (64, 32)),
                "topk": fm.tensor_type("int32", (1, 2)),
                "state": config.ref_type,
                "sentinel": fm.tensor_type("float32", (128, )),
            }
            raw = {name: self.input(name, kind, id=name) for name, kind in kinds.items()}
            values = {
                name:
                fm.F.distributed.force_boxing(
                    raw[name],
                    fm.DistributedType(
                        kinds[name],
                        (fm.SBP.broadcast(), ) * kinds[name].rank,
                        mesh,
                        exclusive=fm.SBP.exclusive((0, 1)) if name == "c" else None,
                    ),
                )
                for name in ("q", "c", "w", "topk")
            }
            slots = fm.F.tensors.reshape(values["c"], (1, 1, 32))
            layer = fm.F.builtin.scalar_const(fm.tensor_type("int32", ()), 0)
            advance = fm.F.builtin.scalar_const(fm.tensor_type("bool", ()), True)
            no_advance = fm.F.builtin.scalar_const(fm.tensor_type("bool", ()), False)
            layout = ("seq", "head", "dim")
            state = fm.F.nn.update_paged_attention_kv_cache(
                slots, raw["state"], layer, no_advance, cache_kind="key", layout=layout, name="cache_key",
            )
            state = fm.F.nn.update_paged_attention_kv_cache(
                slots, state, layer, advance, cache_kind="value", layout=layout, name="cache_value",
            )
            weights = fm.F.tensors.reshape(values["w"], (2, 32, 32))
            keys = fm.F.tensors.slice(weights, starts=(0,), ends=(16,), axes=(1,))
            query = fm.F.tensors.reshape(values["q"], (2, 16, 1))
            query = fm.F.tensors.broadcast_to(query, shape=(2, 16, 32))
            ql = fm.F.tensors.reshape(fm.F.math.reduce_sum(fm.F.math.mul(query, keys), axes=(1,)), (1, 2, 32))
            latent = fm.F.nn.paged_attention(
                ql,
                state,
                layer,
                values["topk"],
                scale=0.25,
                layout=layout,
                hidden_size=64,
                probability_rounding="online_bf16",
                name="latent_attention",
            )
            value_weights = fm.F.tensors.slice(weights, starts=(16,), ends=(32,), axes=(1,))
            latent = fm.F.tensors.reshape(latent, (2, 1, 32))
            latent = fm.F.tensors.broadcast_to(latent, shape=(2, 16, 32))
            products = fm.F.math.mul(latent, value_weights)
            context = fm.F.tensors.reshape(fm.F.math.reduce_sum(products, axes=(2,)), (1, 2, 16))
            context = fm.F.distributed.force_boxing(context, fm.logical_type(context.type))
            split = fm.DistributedType(kinds["sentinel"], (fm.SBP.split_contiguous((0, 1), 1), ), mesh)
            local = fm.F.distributed.force_boxing(raw["sentinel"], split)
            aux = fm.F.distributed.force_boxing(fm.F.math.add(local, local), kinds["sentinel"])
            self.function("main", tuple(raw.values()), (context, aux))

    source = Graph(
        dialect="distributed",
        stage="distribute",
        entry="main",
        metadata={"auto_distribution": {"placement": mesh.to_data()}},
    ).build()
    compiler = Compiler()
    variant = "indexed_mma" if schedule == "bf16_mma" else "indexed"
    base = compiler.target.triton_implementation_model
    catalog = replace(
        base,
        implementations=tuple(
            impl for impl in base.implementations
            if impl.family != "ragged_paged_attention"
            or impl.variant not in ("indexed", "indexed_mma",)
            or impl.variant == variant
        ),
    )
    compiler = compiler_for_target(NvidiaSm90Target(triton_implementation_model=catalog), compiler.options)
    compiled = compiler.compile(source).module
    artifact = write_artifact(compiled, directory / "artifact", target="nvidia-sm90", emit_executable=True)
    manifest, _ = load_artifact(artifact)
    codegen = manifest["codegen"]
    assert codegen["grid"] == [128, 1, 1]
    events = codegen["entry_events"]
    updates = [event for event in events if event.get("call") in {"cache_key", "cache_value"}]
    assert {event["call"] for event in updates} == {"cache_key", "cache_value"}
    assert all(event["execution_kind"] == "synchronized_local" and event["participation_active"] == "True"
               for event in updates)
    assert any(event["kind"] == "barrier" and event["scope"] == "grid"
               and event["before"] == "latent_attention"
               and any(physical["physical_id"].endswith("state.kv_caches") for physical in event["ranges"])
               for event in events)
    assert any(item["kernel"] == "ragged_paged_attention" and item["variant"] == variant
               for item in manifest["codegen"]["kernel_template_specs"])
    return compiled, artifact, config


@pytest.mark.parametrize("schedule", ["simt", "bf16_mma"])
def test_cache_pipeline_preserves_grid_rendezvous_in_artifact(tmp_path, schedule):
    _compile_cache_pipeline(tmp_path, schedule)


def _run_cache_pipeline(directory, schedule):
    import torch
    from flagmega.compiler.core.evaluator import create_paged_attention_state
    from flagmega.runtime import load
    from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime

    torch.set_num_threads(4)
    compiled, artifact, config = _compile_cache_pipeline(directory, schedule)
    runtime = load(artifact, device="cuda:0")
    state = create_paged_attention_state(config, device="cuda")
    state.seq_lens.fill_(1)
    state.slot_mapping.fill_(1)
    for kind in (0, 1):
        state.kv_caches[0, 0, kind, 0, 0].fill_(1)
    values = {
        "q": torch.zeros((1, 2, 16), dtype=torch.bfloat16, device="cuda"),
        "c": torch.full((1, 32), 2, dtype=torch.bfloat16, device="cuda"),
        "w": torch.ones((64, 32), dtype=torch.bfloat16, device="cuda"),
        "topk": torch.tensor([[0, 1]], dtype=torch.int32, device="cuda"),
        "sentinel": torch.arange(128, dtype=torch.float32, device="cuda"),
    }
    buffers = {}
    for value, ids in runtime.buffer_plan.function_map[compiled.entry].parameters:
        if isinstance(compiled.node_map[value].type, fm.RefType):
            buffers.update(
                zip(
                    ids,
                    (state.kv_caches, state.query_start_loc, state.seq_lens, state.slot_mapping, state.block_table),
                    strict=True,
                ))
        else:
            buffers[ids[0]] = values[compiled.node_map[value].attrs["name"]]
    context = torch.empty((1, 2, 16), dtype=torch.bfloat16, device="cuda")
    aux = torch.empty(128, dtype=torch.float32, device="cuda")
    for (_, ids), output in zip(runtime.buffer_plan.function_map[compiled.entry].outputs, (context, aux), strict=True):
        buffers[ids[0]] = output
    args = tuple(buffers[spec["buffer"]] for spec in runtime.external_arguments)
    try:
        TritonCallGraphRuntime.prepare(runtime, *args)
        reports = runtime.resource_report
        print(reports, flush=True)
        TritonCallGraphRuntime.run_into(runtime, *args)
        torch.cuda.synchronize()
        torch.testing.assert_close(context, torch.full_like(context, 48), rtol=0, atol=0)
        torch.testing.assert_close(aux, values["sentinel"] * 2, rtol=0, atol=0)
        assert state.seq_lens.item() == 2
        reports = (reports,) if isinstance(reports, dict) else reports
        assert any(report["grid"] == [128, 1, 1] and report["cooperative_grid"] for report in reports)
        assert all(report["spill_bytes"] == 0 for report in reports)
    finally:
        runtime.close()


@pytest.mark.parametrize("schedule", ["simt", "bf16_mma"])
@pytest.mark.gpu
def test_exclusive_cache_update_rendezvous_then_latent_attention(tmp_path, schedule):
    pytest.importorskip("torch")
    require_nvidia_sm90()
    # Bound the child lifetime: the regression was a device barrier deadlock.
    result = subprocess.run(
        [
            sys.executable, "-c", "import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name='__main__')",
            str(Path(__file__).resolve()), str(tmp_path), schedule
        ],
        cwd=Path(__file__).resolve().parents[8],
        env=dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4"),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    _run_cache_pipeline(Path(sys.argv[1]), sys.argv[2])
