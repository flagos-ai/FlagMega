# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Runtime isolation tests for vendor-owned ABI platform packages."""

from __future__ import annotations

from pathlib import Path

import pytest

from flagmega.lint import evaluate_lint_gate


@pytest.mark.parametrize(
    ("path", "source"),
    [
        ("runtime/probe.py", "from flagmega.abi.platforms.listenai import typed_pool_views\n"),
        (
            "runtime/probe.py",
            "def load():\n    from flagmega.abi.platforms.ascend.geometry import ascend_npu_options\n    return None\n",
        ),
    ],
)
def test_generic_runtime_cannot_import_vendor_abi_platform(tmp_path, path, source):
    file = tmp_path / "src" / "flagmega" / path
    file.parent.mkdir(parents=True)
    file.write_text(source)
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    messages = [finding["message"] for finding in result["findings"]]
    assert any("another vendor's ABI platform package" in message for message in messages), messages


@pytest.mark.parametrize(
    "path",
    [
        "runtime/hal/listenai/probe.py",
        "runtime/hal/ascend/probe.py",
        "runtime/backends/triton/kernels/nvidia/sm120/probe.py",
    ],
)
def test_vendor_runtime_reads_its_own_abi_platform_facts(tmp_path, path):
    """Vendor-owned runtime code may import its own platform ABI package."""
    vendor = next(part for part in Path(path).parts if part in {"listenai", "ascend", "nvidia"})
    file = tmp_path / "src" / "flagmega" / path
    file.parent.mkdir(parents=True)
    file.write_text(f"from flagmega.abi.platforms.{vendor}.geometry import rules\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    assert result["ok"], result["findings"]


@pytest.mark.parametrize(
    ("path", "imported_vendor", "should_report"),
    [
        ("runtime/hal/listenai/ascend/x.py", "ascend", True),
        ("runtime/hal/listenai/ascend/x.py", "listenai", False),
        ("runtime/backends/triton/kernels/nvidia/sm120/x.py", "nvidia", False),
        ("runtime/backends/triton/kernels/nvidia/sm120/x.py", "ascend", True),
        ("runtime/programs/nvidia_helper.py", "nvidia", True),
    ],
)
def test_runtime_abi_ownership_uses_the_vendor_ownership_prefix(
    tmp_path, path, imported_vendor, should_report,
):
    file = tmp_path / "src" / "flagmega" / path
    file.parent.mkdir(parents=True)
    file.write_text(f"from flagmega.abi.platforms.{imported_vendor}.geometry import rules\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    messages = [finding["message"] for finding in result["findings"]]
    reported = any("another vendor's ABI platform package" in message for message in messages)
    assert reported is should_report, messages


@pytest.mark.parametrize(
    "path",
    [
        "runtime/nvidia/shared_helper.py",
        "runtime/programs/listenai/__init__.py",
    ],
)
def test_a_directory_named_after_a_vendor_is_not_ownership(tmp_path, path):
    """Ownership comes from an ownership root, not from any path segment."""
    vendor = "nvidia" if "nvidia" in path else "listenai"
    file = tmp_path / "src" / "flagmega" / path
    file.parent.mkdir(parents=True)
    file.write_text(f"from flagmega.abi.platforms.{vendor}.geometry import rules\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    messages = [finding["message"] for finding in result["findings"]]
    assert any("another vendor's ABI platform package" in message for message in messages), messages


def test_abi_platform_dispatcher_is_not_itself_a_vendor_import(tmp_path):
    """Importing the dispatcher package names no vendor, so the rule stays silent."""
    file = tmp_path / "src" / "flagmega/runtime/probe.py"
    file.parent.mkdir(parents=True)
    file.write_text("from flagmega.abi.platforms import pool_function_arguments_for_platform\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    assert result["ok"], result["findings"]


def test_missing_platform_submodule_import_from_dispatcher_is_reported(tmp_path):
    dispatcher = tmp_path / "src" / "flagmega/abi/platforms/__init__.py"
    dispatcher.parent.mkdir(parents=True)
    dispatcher.write_text('__all__ = ["pool_function_arguments_for_platform"]\n')
    file = tmp_path / "src" / "flagmega/runtime/probe.py"
    file.parent.mkdir(parents=True)
    file.write_text("from flagmega.abi.platforms import future_vendor\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    messages = [finding["message"] for finding in result["findings"]]
    assert any("future_vendor" in message for message in messages), messages


def test_foreign_vendor_abi_import_is_reported_exactly_once(tmp_path):
    """A vendor HAL importing another vendor's ABI facts is one finding, not two."""
    file = tmp_path / "src" / "flagmega/runtime/hal/nvidia/probe.py"
    file.parent.mkdir(parents=True)
    file.write_text("from flagmega.abi.platforms.ascend.geometry import ascend_npu_options\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    assert len(result["findings"]) == 1, result["findings"]


def test_non_platform_foreign_hal_import_still_reports(tmp_path):
    """Suppressing the duplicate must not hide the HAL-specific check."""
    file = tmp_path / "src" / "flagmega/runtime/hal/nvidia/probe.py"
    file.parent.mkdir(parents=True)
    file.write_text("from flagmega.runtime.hal.ascend.hal import hal\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    messages = [finding["message"] for finding in result["findings"]]
    assert any("Non-NVIDIA import in NVIDIA HAL" in message for message in messages), messages
