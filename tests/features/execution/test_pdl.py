# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""PDL contracts and common templates used by executable programs."""

from dataclasses import replace
from pathlib import Path

import pytest

from flagmega import ir
from flagmega.compiler.core.codegen.triton.programs.kernel_programs import target_kernel_programs
from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.lint.rules.arch.generalization import scan_source_hygiene
from flagmega.runtime.backends.triton.prepared import ResourceContract
from flagmega.runtime.hal.nvidia.launch import compilation_options
from flagmega.compiler.targets.nvidia.capability import Sm89Capability, Sm90Capability

def test_pdl_capability_round_trip():
    data = Sm90Capability().to_data()
    assert "pdl" in Sm90Capability.from_data(data).features
    data.pop("supports_pdl")
    assert Sm90Capability.from_data(data).supports_pdl is True
    assert Sm90Capability.from_data({**data, "supports_pdl": False}).supports_pdl is False
    assert Sm89Capability().to_data()["supports_pdl"] is False
    with pytest.raises(IRSchemaError, match="supports_pdl"):
        Sm90Capability(supports_pdl=1)

@pytest.mark.parametrize("value,capability,synchronized,valid", [
    (True, Sm90Capability(), False, True),
    (False, Sm90Capability(supports_pdl=False), False, True),
    (1, Sm90Capability(), False, False),
    (True, Sm89Capability(), False, False),
    (True, Sm90Capability(supports_pdl=False), False, False),
    (True, Sm90Capability(), True, False),
])
def test_program_pdl_validation(value, capability, synchronized, valid):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("bfloat16", (1,)), id="x")
    builder.function("main", (x,), (x,))
    module = builder.build(entry="main")
    program = dict(symbol="flagmega_main_0", calls=("x",), num_warps=4, launch_pdl=value,
                   requires_grid_wide_sync=synchronized)
    module = replace(module, metadata={"kernel_program_partition": [program]})
    if valid:
        assert target_kernel_programs(module, capability)[0]["launch_pdl"] is value
    else:
        with pytest.raises(IRVerificationError, match="PDL|launch_pdl"):
            target_kernel_programs(module, capability)

def test_runtime_pdl_options(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setattr("triton.backends.nvidia.distributed.Distributed.get_extern_libs", lambda self: {})
    contract = ResourceContract(4, 1)
    assert compilation_options(contract, launch_pdl=True)["launch_pdl"] is True
    assert compilation_options(contract, launch_pdl=False)["launch_pdl"] is False
    with pytest.raises(ValueError, match="strict bool"):
        compilation_options(contract, launch_pdl=1)
    with pytest.raises(ValueError, match="NVIDIA"):
        compilation_options(contract, "amd-gfx1100", launch_pdl=True)
    with pytest.raises(ValueError, match="grid-wide"):
        compilation_options(replace(contract, requires_grid_wide_sync=True), launch_pdl=True)

@pytest.mark.parametrize("launch_pdl", (False, True))
def test_program_0_embedding_store_policy(launch_pdl):
    from flagmega.compiler.core.codegen.triton.templates import TritonTemplateRegistry

    call = dict(family="embedding", variant="decode", symbol="flagmega_main_program_0",
                signature="indices, weight, result", rows=1, row_active=True, indices="indices",
                indices_offset=0, vocab_size=1024, local_capacity=32, tile=32, active=32,
                weight_encoding=None, weight_scalar_dtype="tl.bfloat16", weight="weight",
                weight_offset="token_id * 32 + local_offsets", padding_idx=-1, fusion_post_lines=(),
                result="result", result_offset="local_offsets", writer_active=True)
    source = TritonTemplateRegistry().render(
        "kernels/embedding/embedding/_function.py.jinja",
        dict(render_calls=[call], launch_pdl=launch_pdl, mesh_size=1, mesh_hierarchy=(), distributed_entry=False),
    )
    assert ('eviction_policy="evict_last"' in source.partition("tl.store(")[2]) == launch_pdl

    decorator = "@triton.jit" if launch_pdl else "@triton.jit(noinline=True)"
    assert source.partition("def flagmega_main_program_0")[0].strip() == decorator

@pytest.mark.parametrize("launch_pdl", (False, True))
def test_program_0_rotary_embedding_inline_and_store_policy(launch_pdl):
    from flagmega.compiler.core.codegen.triton.templates import TritonTemplateRegistry

    call = dict(family="rotary_embedding", variant="decode", uses_decode_template=True, prefill_tile=False,
                symbol="rotary", signature="position, table, cos, sin",
                sequence_lengths="position", local_capacity=32, tile=32, active=True,
                dimension_coordinate="rotary_offsets", cache_table="table",
                cache_offsets=("rotary_offsets", "32 + rotary_offsets"), cosine="cos", sine="sin",
                cosine_offset="rotary_offsets", sine_offset="rotary_offsets",
                cosine_writer_active=True, sine_writer_active=True, bounded_accurate=False)
    source = TritonTemplateRegistry().render(
        "kernels/attention/rotary_embedding/decode.py.jinja",
        dict(render_calls=[call], launch_pdl=launch_pdl, mesh_size=1, mesh_hierarchy=(), distributed_entry=False),
    )
    assert source.partition("def rotary")[0].strip().splitlines()[-1] == (
        "@triton.jit" if launch_pdl else "@triton.jit(noinline=True)")
    assert source.count('eviction_policy="evict_last"') == (2 if launch_pdl else 0)



@pytest.mark.parametrize(
    ("fields", "runtime_symbols", "eligible"),
    [
        ({}, (), True),
        ({"requires_grid_wide_sync": True}, (), False),
        ({"program_kind": "persistent"}, (), False),
        ({"stream_index": 1}, (), False),
        ({}, ("tokens",), False),
    ],
)
def test_optional_static_pdl_checks_final_schedule(fields, runtime_symbols, eligible):
    from types import SimpleNamespace

    from flagmega.abi.programs.validation import _verify_bounded_pdl
    from flagmega.compiler.core.codegen.triton.programs.kernel_programs import _can_enable_static_pdl
    from flagmega.errors import ArtifactError

    capability = Sm90Capability().to_data()
    module = SimpleNamespace(metadata={"prefer_static_pdl": True, "target_capability": capability})
    abi = SimpleNamespace(target_platform="nvidia", capability_snapshot=capability)
    binding = {"runtime_dim_symbols": runtime_symbols}
    launch = {"symbol": "entry", "program_kind": "ordinary", "requires_grid_wide_sync": False, **fields}

    assert _can_enable_static_pdl(module, {"runtime_binding": binding}, {"kernels": [launch]}) is eligible
    assert _verify_bounded_pdl(module, abi, [launch], binding) == set()
    enabled = {**launch, "launch_pdl": True}
    if eligible:
        assert _verify_bounded_pdl(module, abi, [enabled], binding) == {"entry"}
        with pytest.raises(ArtifactError, match="runtime binding"):
            _verify_bounded_pdl(module, abi, [enabled])
    else:
        with pytest.raises(ArtifactError, match="ordinary single-stream schedule"):
            _verify_bounded_pdl(module, abi, [enabled], binding)

def test_hygiene():
    report = scan_source_hygiene(Path(__file__).resolve().parents[3])
    assert not report["violations"]


@pytest.mark.parametrize("case", ["readonly", "no_prefetch", "stream", "dynamic", "fork", "reused"])
def test_early_pdl_release_requires_a_readonly_prefetch_successor(case):
    from flagmega.compiler.core.codegen.triton.programs.structured.pdl import enable_bounded_pdl

    producer = {"symbol": "producer", "render_calls": []}
    consumer = {
        "symbol": "consumer",
        "render_calls": [{"handles_pdl": True, "readonly_pdl_prefetch": case != "no_prefetch"}],
    }
    launches = [
        {
            "entry_symbol": name, "program_kind": "ordinary", "invocation_kind": "program",
            "requires_grid_wide_sync": False,
        }
        for name in ("producer", "consumer")
    ]
    if case == "stream":
        launches[1]["stream_index"] = 1
    if case == "dynamic":
        launches[1]["dynamic_grid_expressions"] = (("tokens",),)
    if case == "fork":
        launches[0]["fork_shared"] = True
    if case == "reused":
        launches.append(launches[0].copy())
    enable_bounded_pdl({"programs": [producer, consumer], "kernels": launches})
    assert producer.get("release_for_readonly_prefetch", False) is (case == "readonly")
