# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for runtime/programs reorganization, shared abstractions, and HAL boundaries."""

from __future__ import annotations

from pathlib import Path

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.runtime.backends.cpp import cpp_counter_epoch, cpp_programs, cpp_slots
from flagmega.runtime.backends.triton import (
    kernel_programs,
    prepared,
    prepared_resources,
    program_arguments,
)
from flagmega.runtime.core import tensor_descriptor
from flagmega.runtime.hal import builtin_device_hal
from flagmega.runtime.host_staged import (
    VerifyTransaction,
)
from flagmega.runtime.host_staged import (
    base as host_staged_base,
)
from flagmega.runtime.host_staged import (
    cpp_bundle as cpp_bundle_runtime,
)
from flagmega.runtime.host_staged import (
    lifecycle as host_staged_lifecycle,
)
from flagmega.runtime.host_staged import (
    multi_bucket as host_staged_buckets,
)
from flagmega.runtime.programs import (
    binding_eval,
    multi_bucket_runtime,
)
from flagmega.runtime.programs.execution import call_graph_dispatch
from flagmega.serving.speculative import DraftPolicy, SpeculativeStep


def test_shared_binding_eval_serves_both_triton_and_cpp():
    roots = [object(), 10, 3]
    assert binding_eval.resolve_binding_value({"kind": "immediate", "value": 7}, roots) == ("immediate", 7, 0)
    assert binding_eval.resolve_binding_value({"kind": "argument", "source": 0}, roots) == ("argument", roots[0], 0)
    assert binding_eval.resolve_binding_value(
        {"kind": "scalar_argument", "source": 1, "add": 5}, roots
    ) == ("scalar_argument", 15, 0)
    assert binding_eval.resolve_binding_value(
        {"kind": "pointer", "source": 0, "byte_offset": 64, "linear_source": 2, "linear_stride_bytes": 16},
        roots,
        allow_linear=True,
    ) == ("pointer", roots[0], 112)

    with pytest.raises(RuntimeContractError, match="root index"):
        binding_eval.resolve_binding_value({"kind": "argument", "source": 99}, roots)


def test_host_staged_runtime_base_shared_by_multi_bucket_and_cpp_bundle():
    assert issubclass(host_staged_buckets.HostStagedMultiBucketRuntime, host_staged_base.HostStagedRuntimeBase)
    assert issubclass(cpp_bundle_runtime.HostStagedCppBundleRuntime, host_staged_base.HostStagedRuntimeBase)
    assert host_staged_base.HostStagedRuntimeBase._validate_host_prefill_tokens(
        [1, 2, 3], state_length=0, vocab_size=10, capacity=8,
    ) == [1, 2, 3]
    with pytest.raises(RuntimeContractError, match="valid token IDs"):
        host_staged_base.HostStagedRuntimeBase._validate_host_prefill_tokens(
            [10], state_length=0, vocab_size=10, capacity=8,
        )
    with pytest.raises(RuntimeContractError, match="cache capacity"):
        host_staged_base.HostStagedRuntimeBase._validate_host_prefill_tokens(
            [1, 2, 3], state_length=6, vocab_size=10, capacity=8,
        )


def test_amd_hal_owns_split_serve_vmm_policy():
    assert builtin_device_hal("amd-gfx1201").supports_split_serve_vmm is True
    assert builtin_device_hal("nvidia-sm120").supports_split_serve_vmm is False
    assert builtin_device_hal("cpu-aarch64").supports_split_serve_vmm is False


def test_programs_backends_hexagon_and_speculative_layout_boundaries():
    programs_dir = Path(multi_bucket_runtime.__file__).resolve().parent
    all_program_files = {p.relative_to(programs_dir).as_posix() for p in programs_dir.rglob("*.py")}
    assert not any("hexagon" in name for name in all_program_files)
    assert not any("dflash2" in name for name in all_program_files)
    assert not any("speculative" in name for name in all_program_files)
    assert not any("host_" in name for name in all_program_files)
    assert "cpp_programs.py" not in all_program_files
    assert "cpp_bundle_runtime.py" not in all_program_files
    assert "kernel_programs.py" not in all_program_files
    assert "program_arguments.py" not in all_program_files
    assert not (programs_dir / "speculative_draft").exists()

    runtime_dir = programs_dir.parent
    assert not (runtime_dir / "ple_gguf.py").exists()
    assert not (runtime_dir / "speculative").exists()
    assert not (runtime_dir / "entries" / "host_staged").exists()
    assert not (runtime_dir / "core" / "prepared.py").exists()
    assert not (runtime_dir / "core" / "prepared_resources.py").exists()
    # Thin state re-export shims and host_staged state modules are removed from runtime/states/.
    for removed in (
        "dsa_indexer.py", "gdn.py", "kda.py", "paged_attention.py", "recurrent.py",
        "host_staged_state.py", "host_staged_lifecycle.py", "speculative_trace.py",
    ):
        assert not (runtime_dir / "states" / removed).exists()
    # Pure host table storage must not depend on runtime.states or runtime.host_staged.
    for table_file in (runtime_dir / "memory" / "host_tables").glob("*.py"):
        table_text = table_file.read_text(encoding="utf-8")
        assert "runtime.states" not in table_text, f"{table_file.name} imports runtime.states"
        assert "runtime.host_staged" not in table_text, f"{table_file.name} imports runtime.host_staged"

    # Backend-specific modules live under their owning backends.
    assert Path(cpp_programs.__file__).parent.name == "cpp"
    assert Path(cpp_slots.__file__).parent.name == "cpp"
    assert Path(cpp_counter_epoch.__file__).parent.name == "cpp"
    assert Path(kernel_programs.__file__).parent.name == "triton"
    assert Path(program_arguments.__file__).parent.name == "triton"
    assert Path(prepared.__file__).parent.name == "triton"
    assert Path(prepared_resources.__file__).parent.name == "triton"
    assert callable(DraftPolicy) and callable(SpeculativeStep) and callable(VerifyTransaction)

    # Entries TMA descriptors delegate to DeviceHal instead of importing nvidia directly.
    tma_text = Path(tensor_descriptor.__file__).resolve().read_text(encoding="utf-8")
    assert "runtime.hal.nvidia.tensor_map" not in tma_text

    # Core orchestration, prepared launchers, states, and C++ counter-epoch modules must not hardcode torch.cuda.
    for module in (
        call_graph_dispatch,
        multi_bucket_runtime,
        host_staged_buckets,
        cpp_bundle_runtime,
        cpp_counter_epoch,
        prepared,
        prepared_resources,
        host_staged_lifecycle,
    ):
        text = Path(module.__file__).resolve().read_text(encoding="utf-8")
        assert "torch.cuda" not in text, f"{module.__name__} still hardcodes torch.cuda"
        assert ".cuda_stream" not in text, f"{module.__name__} still hardcodes .cuda_stream"
    assert "torch.version.hip" not in Path(cpp_bundle_runtime.__file__).resolve().read_text(encoding="utf-8")


def test_runtime_decoupling_and_colocated_test_boundaries():
    programs_dir = Path(multi_bucket_runtime.__file__).resolve().parent
    runtime_dir = programs_dir.parent
    repo_root = runtime_dir.parents[2]

    # Legacy compat forwarding shells and misplaced modules are gone.
    assert not (runtime_dir / "core" / "module.py").exists()
    assert not (runtime_dir / "backends" / "cpp" / "module.py").exists()
    assert not (runtime_dir / "memory" / "offload").exists()
    assert not (runtime_dir / "memory" / "state_storage.py").exists()
    assert not (runtime_dir / "states" / "verify_state.py").exists()
    assert not (programs_dir / "execution" / "bucket_workspace.py").exists()
    assert not (repo_root / "tests" / "runtime").exists()

    # Hexagon HAL contains only hardware/driver code; pipeline lives under runtime/pipelines/hexagon/.
    hex_hal_py = {p.name for p in (runtime_dir / "hal" / "hexagon").glob("*.py")}
    assert hex_hal_py == {"__init__.py", "cpp_launcher.py", "hal.py"}
    assert (runtime_dir / "pipelines" / "hexagon" / "pipeline.py").is_file()

    # HAL must not inspect model-specific op names such as nn.gated_delta_net.
    for path in (runtime_dir / "hal").rglob("*.py"):
        if "tests" in path.relative_to(runtime_dir / "hal").parts:
            continue
        assert "nn.gated_delta_net" not in path.read_text(encoding="utf-8"), path

    # Lower runtime layers must not import upward into runtime.entries.*.
    for layer in ("core", "memory", "programs", "states", "hal"):
        layer_dir = runtime_dir / layer
        for path in layer_dir.rglob("*.py"):
            if "tests" in path.relative_to(layer_dir).parts:
                continue
            assert "flagmega.runtime.entries." not in path.read_text(encoding="utf-8"), path

    # Generic runtime/programs/ (except extension bootstrap) must not hardcode offload/host_staged/verify.
    for path in programs_dir.rglob("*.py"):
        rel = path.relative_to(programs_dir)
        if "tests" in rel.parts or rel.as_posix() == "extension.py":
            continue
        text = path.read_text(encoding="utf-8")
        for forbidden in ("expert_bank", "speculative_verify", "runtime.host_staged", "dflash2"):
            assert forbidden not in text, f"{rel} still couples to {forbidden!r}"

    # Generic core/loader.py delegates package loading via registry.
    loader_text = (runtime_dir / "core" / "loader.py").read_text(encoding="utf-8")
    for forbidden in ("host_staged", "HostStaged", "VerifiedCppProgramBundle", "VerifiedMultiBucketPackage"):
        assert forbidden not in loader_text, f"core/loader.py still couples to {forbidden!r}"

