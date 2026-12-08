# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The on-disk layout created and discovered by ``flagmega opt``."""

import json
from pathlib import Path

import pytest
import yaml

import flagmega.cli as cli
from flagmega.optimize import hook
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod


def test_init_creates_the_local_layout(tmp_path, manifest, capsys) -> None:
    work = tmp_path / "work"
    run = work / ".local" / "optimize"
    init = ["opt", "init", "--work-dir", str(work)]

    assert cli.main([*init, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["draft"] == str(run / "task.yaml")
    assert (run / "task.yaml").is_file()
    assert not (run / "task.frozen.yaml").exists()
    for name in ("state", "jobs", "figures"):
        assert (run / name).is_dir()
    assert list((work / "artifacts").iterdir()) == [work / "artifacts" / ".gitkeep"]
    assert (work / "figures").is_dir()
    assert (work / ".gitignore").read_text().splitlines() == ["/.local"]
    assert not (work / "optimize").exists()

    assert cli.main([*init, "--answers", json.dumps(manifest()), "--apply"]) == 0
    assert (run / "task.frozen.yaml").is_file()
    assert (run / "task.frozen.sha256").is_file()


@pytest.mark.parametrize("original", [b"# existing\r\n/keep\r\n", b"/keep"])
def test_init_appends_the_gitignore_entry_once(tmp_path, original) -> None:
    ignore = tmp_path / ".gitignore"
    ignore.write_bytes(original)
    init = ["opt", "init", "--work-dir", str(tmp_path)]

    assert cli.main(init) == 0
    expected = original + (b"" if original.endswith(b"\n") else b"\n") + b"/.local\n"
    assert ignore.read_bytes() == expected
    assert cli.main([*init, "--force"]) == 0
    assert ignore.read_bytes() == expected


def test_init_keeps_a_legacy_run_and_prints_its_hint_once(tmp_path, manifest, capsys) -> None:
    legacy = tmp_path / "optimize"
    legacy.mkdir()
    draft = legacy / "task.yaml"
    original = yaml.safe_dump(manifest()).encode()
    draft.write_bytes(original)
    init = ["opt", "init", "--work-dir", str(tmp_path)]

    assert task_mod.optimize_dir(tmp_path) == legacy
    assert cli.main([*init, "--apply"]) == 0
    assert sum(".local/" in line for line in capsys.readouterr().out.splitlines()) == 1
    assert (legacy / "task.frozen.yaml").is_file()
    state_mod.ensure_state(tmp_path)
    snapshot = (legacy / "state" / "run.json").read_bytes()
    frozen = (legacy / "task.frozen.yaml").read_bytes()

    for command in ("init", "status", "brief", "status", "brief"):
        assert cli.main(["opt", command, "--work-dir", str(tmp_path)]) == 0
        assert ".local/" not in capsys.readouterr().out
    assert draft.read_bytes() == original
    assert (legacy / "task.frozen.yaml").read_bytes() == frozen
    assert (legacy / "state" / "run.json").read_bytes() == snapshot
    assert not (tmp_path / ".local").exists()


def test_init_preserves_legacy_layout_when_only_its_state_exists(tmp_path, capsys) -> None:
    legacy = tmp_path / "optimize"
    (legacy / "state").mkdir(parents=True)
    assert cli.main(["opt", "init", "--work-dir", str(tmp_path)]) == 0
    assert ".local/" in capsys.readouterr().out
    assert task_mod.optimize_dir(tmp_path) == legacy
    assert (legacy / "task.yaml").is_file()
    assert not (tmp_path / ".local").exists()


@pytest.mark.parametrize("layout", [Path("optimize"), Path(".local/optimize")])
def test_discovery_from_a_nested_cwd(tmp_path, monkeypatch, capsys, layout) -> None:
    run = tmp_path / layout
    run.mkdir(parents=True)
    (run / "task.yaml").touch()
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)

    assert hook.find_work_dir() == tmp_path
    assert task_mod.discover_work_dir() == tmp_path
    assert cli.main(["opt", "brief"]) == 0
    assert f"task draft at {layout}/task.yaml" in capsys.readouterr().out


@pytest.mark.parametrize("target", ["state/run.json", "jobs/j001/done.json"])
def test_hook_refuses_writes_under_the_local_run(tmp_path, target) -> None:
    run = tmp_path / ".local" / "optimize"
    run.mkdir(parents=True)
    (run / "task.yaml").touch()
    (run / "task.frozen.yaml").touch()
    path = run / target

    for tool, tool_input in (
        ("Write", {"file_path": str(path)}),
        ("Bash", {"command": f"echo x > {path.relative_to(tmp_path)}"}),
    ):
        payload = {"cwd": str(tmp_path), "tool_name": tool, "tool_input": tool_input}
        assert hook.guard(payload) == hook.STATE_REASON


@pytest.mark.parametrize("legacy", [False, True], ids=["local", "legacy"])
def test_figures_publish_defaults_to_the_layouts_figure_directory(tmp_path, manifest, capsys, legacy) -> None:
    if legacy:
        (tmp_path / "optimize" / "state").mkdir(parents=True)
    assert cli.main([
        "opt", "init", "--work-dir", str(tmp_path), "--answers", json.dumps(manifest()), "--apply",
    ]) == 0
    capsys.readouterr()
    state_mod.ensure_state(tmp_path)
    publish = ["opt", "figures", "publish", "--work-dir", str(tmp_path), "--json"]
    live = tmp_path / ("optimize" if legacy else ".local/optimize") / "figures"
    expected = live if legacy else tmp_path / "figures"

    assert cli.main(publish) == 0
    result = json.loads(capsys.readouterr().out)
    assert Path(result["output"]) == expected
    assert Path(result["snapshot"]).parent == expected / "snapshots"
    assert Path(result["snapshot"]).is_file()
    assert (live / "dashboard.md").is_file()

    override = tmp_path / "published"
    assert cli.main([*publish, "--output", str(override)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert Path(result["output"]) == override
    assert Path(result["snapshot"]).is_file()
