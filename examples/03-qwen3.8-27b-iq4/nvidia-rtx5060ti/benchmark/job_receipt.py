"""Run one recorded build command and write its receipt.

``compile.py`` runs every compiler command through this file, so each command
leaves its argv, working directory, exit code, retained stdout/stderr, and the
hashes of its declared outputs under ``.local/jobs/<job_id>/``. The receipt
schema (``flagmega.job-receipt/v1``) is the one the original tutorial session
recorded, so receipts from that session and from a fresh build compare
directly.

    python benchmark/job_receipt.py --work-dir . --job .local/trials/full64/jobs/import.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

RECEIPT_SCHEMA = "flagmega.job-receipt/v1"
_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def contained(base, value):
    path = (base / value).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"path leaves {base}: {value}")
    return path


def run_job(work_dir, job_path, agent):
    """Run ``job_path``'s argv and return ``(receipt_path, exit status)``."""
    work_dir = Path(work_dir).resolve()
    job = json.loads(Path(job_path).read_text())
    if job.get("agent_name") != agent:
        raise ValueError("job actor does not match its owner")
    if not isinstance(job.get("job_id"), str) or not _JOB_ID.fullmatch(job["job_id"]):
        raise ValueError(f"invalid job id: {job.get('job_id')!r}")
    argv = job.get("argv")
    if not (isinstance(argv, list) and argv and all(isinstance(item, str) and item for item in argv)):
        raise ValueError("argv must be a nonempty list of strings")
    for item in job.get("input_files", []):
        path = contained(work_dir, item["path"])
        if not path.is_file() or sha(path) != item["sha256"]:
            raise ValueError(f"job input changed: {item['path']}")
    log_dir = work_dir / ".local/jobs" / job["job_id"]
    log_dir.mkdir(parents=True, exist_ok=False)
    cwd = (work_dir / job.get("cwd", ".")).resolve()
    receipt = {
        "schema": RECEIPT_SCHEMA, "job_id": job["job_id"], "agent_name": agent, "job_sha256": sha(job_path),
        "argv": argv, "cwd": str(cwd), "started_at_utc": datetime.now(timezone.utc).isoformat(), "outputs": [],
        "measurement_ids": job.get("measurement_ids", []), "input_identities": job.get("input_identities", {}),
    }
    with (log_dir / "stdout.log").open("wb") as out, (log_dir / "stderr.log").open("wb") as err:
        try:
            receipt["exit_code"] = subprocess.run(argv, cwd=cwd, stdout=out, stderr=err, check=False).returncode
        except OSError as error:
            err.write(str(error).encode())
            receipt["exit_code"] = 127
    receipt["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
    for item in job.get("expected_outputs", []):
        path = contained(work_dir, item["path"])
        valid = path.is_file() and path.stat().st_size >= item.get("min_bytes", 1)
        receipt["outputs"].append({"path": item["path"], "valid": valid, "sha256": sha(path) if path.is_file() else None})
    completed = receipt["exit_code"] == 0 and all(item["valid"] for item in receipt["outputs"])
    receipt["status"] = "completed" if completed else "failed"
    receipt["logs"] = [{"path": str((log_dir / name).relative_to(work_dir)), "sha256": sha(log_dir / name)}
                       for name in ("stdout.log", "stderr.log")]
    receipt_path = log_dir / "receipt.json"
    with receipt_path.open("x") as stream:
        stream.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt_path, 0 if completed else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--agent", default="graph optimizer", help="The job's recorded owner")
    args = parser.parse_args(argv)
    try:
        receipt, status = run_job(args.work_dir, args.job, args.agent.replace("_", " "))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")
    print(receipt)
    return status


if __name__ == "__main__":
    sys.exit(main())
