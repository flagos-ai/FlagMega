# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for DONE-phase closure: final profile, clean figure publishing, and curated artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import flagmega.cli as cli
from flagmega.optimize import artifacts as artifacts_mod
from flagmega.optimize import brief as brief_mod
from flagmega.optimize import figures as figures_mod
from flagmega.optimize import gates
from flagmega.optimize import state as state_mod
from flagmega.optimize.errors import StateError

from .conftest import FAKE_DIGEST, record_profile_job


def _make_exec_artifact(directory: Path, *, tag: str = "v1") -> tuple[Path, str]:
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "flagmega.artifact/v1",
        "target": "nvidia-sm120",
        "tag": tag,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (directory / "artifact.json").write_bytes(manifest_bytes)
    (directory / "generated_kernels.py").write_text(
        f"# generated kernels ({tag})\nFLAGMEGA_KERNEL_PROGRAMS = []\n",
        encoding="utf-8",
    )
    (directory / "ir").mkdir(parents=True, exist_ok=True)
    (directory / "ir" / "final.script").write_text(
        f"// FlagMega bufferized_tir stage=bufferized_tir semantic_hash={'a' * 64}\n",
        encoding="utf-8",
    )
    (directory / "assets").mkdir(parents=True, exist_ok=True)
    (directory / "assets" / "rdata.bin").write_bytes(b"\x00" * 64)
    return directory, hashlib.sha256(manifest_bytes).hexdigest()


def test_done_phase_accepts_final_best_profile_and_gates_closure(harness, capsys) -> None:
    """When the closing S2 loop produces a new winning artifact, DONE requires its profile,
    published lightweight artifacts, and a fresh report with clean single-snapshot figures."""

    h = harness(goal={"target": 44.0}, stop={"target_metric": 44.0})
    art2, sha2 = _make_exec_artifact(h.work / ".local_builds" / "g002", tag="g002")

    h.baseline()
    h.sota_e2e()
    h.begin()

    # S1 loop produces FAKE_DIGEST (h.work / "artifact").
    h.loop(value=38.0)
    h.close("s1_pass")
    art1, sha1 = h.work / "artifact", FAKE_DIGEST

    # S2 loop profiles art1 (sha1) at entry, then ships art2 (sha2) and hits target -> DONE.
    h.start()
    h.profile(hotspots=["k_mlp"])
    h.advance("GRAPH_PLAN")
    h.analysis()
    h.plan([h.plan_kernel("k_mlp", no_sota=True)])
    h.advance("KERNEL_LOOPS")
    h.kernel_result("k_mlp", 0.5)
    h.kernel_trace("k_mlp")
    h.advance("INTEGRATE")
    h.apply({
        "type": "record_artifact",
        "path": str(art2),
        "artifact_sha256": sha2,
        "verify_exit_code": 0,
        "verified": True,
    })
    h.analysis(artifact_sha256=sha2)
    h.advance("VERIFY_MEASURE")
    h.candidate(45.0, artifact_sha256=sha2)
    h.advance("DECIDE")
    h.close("s2_done")

    assert h.state["phase"] == "DONE"
    assert h.state["measurements"]["best"]["artifact_sha256"] == sha2
    assert h.state["profile"]["artifact_sha256"] == sha1

    # Simulate pre-existing stale artifacts/ and stale figures/ from an earlier run.
    (h.work / "artifacts").mkdir(parents=True, exist_ok=True)
    (h.work / "artifacts" / ".gitkeep").write_text("", encoding="utf-8")
    (h.work / "figures" / "snapshots").mkdir(parents=True, exist_ok=True)
    (h.work / "figures" / "snapshots" / "state-deadbeef0000.json").write_text("{}", encoding="utf-8")
    (h.work / "figures" / "stale-old-kernel.svg").write_text("<svg/>", encoding="utf-8")

    # 1. Brief and done gate immediately point out that final_profile is stale.
    assert "opt profile capture" in brief_mod.build(h.work)["next"]
    done_gate = gates.evaluate(state_mod.load_state(h.work), "done")
    assert done_gate["pass"] is False
    assert next(c for c in done_gate["checks"] if c["id"] == "final_profile")["ok"] is False

    # Profiling the wrong (non-best) artifact in DONE is refused.
    bad_job, bad_prof = record_profile_job(h.work, artifact=art1, digest=sha1)
    with pytest.raises(StateError, match="current best artifact"):
        state_mod.apply_event(
            h.work,
            {"type": "record_profile", "profile": json.loads(bad_prof.read_text()), "path": str(bad_prof), "job": bad_job},
        )

    # 2. Recording the final best artifact's profile in DONE succeeds via CLI.
    good_job, good_prof = record_profile_job(h.work, artifact=art2, digest=sha2)
    assert cli.main(["opt", "profile", "--work-dir", str(h.work), "--file", str(good_prof), "--job", good_job]) == 0
    capsys.readouterr()

    # 3. Brief now prompts to publish lightweight artifacts into artifacts/.
    assert "opt artifact publish" in brief_mod.build(h.work)["next"]
    assert cli.main(["opt", "artifact", "publish", "--work-dir", str(h.work), "--json"]) == 0
    pub_art = json.loads(capsys.readouterr().out)
    assert pub_art["artifact_sha256"] == sha2
    assert not (h.work / "artifacts" / ".gitkeep").exists()
    assert not list((h.work / "artifacts").rglob("*.bin"))
    assert (h.work / "artifacts" / "generated" / "generated_kernels.py").is_file()
    assert (h.work / "artifacts" / "ir" / "bufferized_tir" / "final.script").is_file()
    assert artifacts_mod.verify_published(h.work / "artifacts", expected_best_sha256=sha2) == []

    # 4. Brief now prompts for the report. A report embedding a nonexistent figure is refused.
    assert "opt report" in brief_mod.build(h.work)["next"]
    readme = h.work / "README.md"
    readme.write_text("# Report\n\n![broken](./figures/does-not-exist.svg)\n", encoding="utf-8")
    assert cli.main(["opt", "report", "--work-dir", str(h.work), "--file", str(readme)]) == 40
    assert "does-not-exist" in capsys.readouterr().err

    # 5. A valid report embedding all 4 top-level charts succeeds, cleans stale snapshots/SVGs,
    # and passes `opt gate --stage done` with zero waivers.
    readme.write_text(
        "# Report\n\n"
        "![history](./figures/history.svg)\n"
        "![comparison](./figures/comparison.svg)\n"
        "![operators](./figures/operator-latency.svg)\n"
        "![trace](./figures/graph-trace.svg)\n",
        encoding="utf-8",
    )
    assert cli.main(["opt", "report", "--work-dir", str(h.work), "--file", str(readme), "--json"]) == 0
    rep_out = json.loads(capsys.readouterr().out)
    assert rep_out["verdict"] == "target_met"

    # Stale snapshot and stale SVG are gone; exactly 1 snapshot remains.
    snapshots = list((h.work / "figures" / "snapshots").glob("state-*.json"))
    assert len(snapshots) == 1
    assert snapshots[0].name != "state-deadbeef0000.json"
    assert not (h.work / "figures" / "stale-old-kernel.svg").exists()
    for fig_name in ("history", "comparison", "operator-latency", "graph-trace"):
        assert (h.work / "figures" / f"{fig_name}.svg").is_file()
        figures_mod.validate_source(h.work / "figures" / "sources" / f"{fig_name}.json")

    assert brief_mod.build(h.work)["next"] == "done; no further action"
    final_gate = gates.evaluate(state_mod.load_state(h.work), "done")
    assert final_gate["pass"] is True, final_gate["summary"]
    assert final_gate["waived"] is False
    check_ids = {c["id"]: c["ok"] for c in final_gate["checks"]}
    assert check_ids == {
        "s2_gate": True,
        "final_profile": True,
        "report": True,
        "published_artifacts": True,
    }

    # 6. Editing README.md after `opt report` causes `gate --stage done` and `brief` to catch the drift.
    readme.write_text(readme.read_text(encoding="utf-8") + "\nextra unrecorded line\n", encoding="utf-8")
    drifted_gate = gates.evaluate(state_mod.load_state(h.work), "done")
    assert drifted_gate["pass"] is False
    assert "changed since" in next(c for c in drifted_gate["checks"] if c["id"] == "report")["detail"]
    assert "opt report" in brief_mod.build(h.work)["next"]
    assert FAKE_DIGEST


def test_artifact_publish_supports_multi_entry_subdirs_and_refuses_clutter(tmp_path, capsys) -> None:
    """``flagmega opt artifact publish --subdir`` coexists cleanly with root entries and rejects .bin leaks."""

    work = tmp_path / "work"
    work.mkdir()
    # Minimal initialized task so `--work-dir` resolves.
    assert cli.main(["opt", "init", "--work-dir", str(work)]) == 0
    capsys.readouterr()

    decode_art, decode_sha = _make_exec_artifact(tmp_path / "builds" / "decode_t1", tag="decode_t1")
    mtp_art, mtp_sha = _make_exec_artifact(tmp_path / "builds" / "verify_t6", tag="verify_t6")

    assert cli.main([
        "opt", "artifact", "publish", "--work-dir", str(work),
        "--artifact", str(decode_art), "--json",
    ]) == 0
    capsys.readouterr()

    assert cli.main([
        "opt", "artifact", "publish", "--work-dir", str(work),
        "--artifact", str(mtp_art), "--subdir", "mtp/verify_t6", "--json",
    ]) == 0
    capsys.readouterr()

    published = json.loads((work / "artifacts" / "published.json").read_text(encoding="utf-8"))
    assert set(published["entries"]) == {".", "mtp/verify_t6"}
    assert published["entries"]["."]["artifact_sha256"] == decode_sha
    assert published["entries"]["mtp/verify_t6"]["artifact_sha256"] == mtp_sha
    assert artifacts_mod.verify_published(work / "artifacts", expected_best_sha256=mtp_sha) == []

    # Dropping a stray .bin file into artifacts/ is flagged by verify_published.
    (work / "artifacts" / "leaked.bin").write_bytes(b"123")
    problems = artifacts_mod.verify_published(work / "artifacts", expected_best_sha256=mtp_sha)
    assert any("leaked.bin" in p for p in problems)

