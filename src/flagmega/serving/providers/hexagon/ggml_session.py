# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Connect a serving session to an external GGML provider process."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.errors import ArtifactError
from flagmega.serving.providers.ggml import LlamaServerSession, pick_free_port
from flagmega.serving.providers.hexagon.ggml_manifest import HEXAGON_GGML_BACKEND, verify_hexagon_ggml_artifact
from flagmega.serving.providers.hexagon.ggml_schema import parse_positive_int as _parse_positive_int


def _find_hexagon_driver_dir() -> Path:
    repo = Path(r"C:\Windows\System32\DriverStore\FileRepository")
    if repo.is_dir():
        candidates = sorted(
            (entry for entry in repo.glob("qcnspmcdm*") if entry.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    raise ArtifactError("Hexagon NPU driver (qcnspmcdm*) not found: install the Snapdragon NPU driver first.")

def _check_windows_catalog_signature(catalog_path: Path, enable_script: Path) -> None:
    if sys.platform != "win32" or not catalog_path.is_file():
        return
    cmd = [
        "powershell",
        "-NoProfile",
        "-Command",
        f"(Get-AuthenticodeSignature -LiteralPath '{catalog_path}').Status",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    except OSError:
        return
    status = proc.stdout.strip()
    if status and status != "Valid":
        raise ArtifactError(
            f"The Hexagon NPU catalog signature is {status!r}. "
            f"Run '{enable_script}' once in an administrator PowerShell and restart Windows."
        )

def _check_no_competing_llama_process() -> None:
    if sys.platform != "win32":
        return
    cmd = [
        "powershell",
        "-NoProfile",
        "-Command",
        "(Get-Process -Name 'llama-*' -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id) -join ','",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    except OSError:
        return
    pids = proc.stdout.strip()
    if pids:
        raise ArtifactError(
            f"Another llama.cpp NPU process is already running (PID {pids}). "
            "Only one Hexagon NPU process may run at a time."
        )

def _resolve_gguf_path(artifact_dir: Path, runtime: Mapping[str, Any], override: Path | None) -> Path:
    gguf_meta = runtime.get("gguf") if isinstance(runtime.get("gguf"), Mapping) else {}
    expected_name = str(gguf_meta.get("file") or "")
    rel_bundled = str(gguf_meta.get("path") or "")

    candidates: list[Path] = []
    if override is not None:
        if override.is_file():
            candidates.append(override)
        elif override.is_dir() and expected_name:
            candidates.append(override / expected_name)
    if rel_bundled:
        candidates.append(artifact_dir / rel_bundled)
    if expected_name:
        candidates.append(artifact_dir / expected_name)
        candidates.append(artifact_dir.parent / expected_name)

    for candidate in candidates:
        if candidate.is_file():
            expected_bytes = int(gguf_meta.get("bytes") or 0)
            actual_bytes = candidate.stat().st_size
            if expected_bytes > 0 and actual_bytes != expected_bytes:
                raise ArtifactError(
                    f"GGUF file {candidate} has {actual_bytes} bytes, expected {expected_bytes} bytes "
                    f"({gguf_meta.get('source') or expected_name})."
                )
            return candidate.resolve()

    raise ArtifactError(
        f"GGUF model file {expected_name or '<gguf>'} not found under {artifact_dir}. "
        "Bundle it in the variant branch or pass --checkpoint <path-to-gguf>."
    )

class HexagonGgmlServerSession(LlamaServerSession):
    """Managed ``llama-server`` subprocess backing ``flagmega serve`` for Hexagon v81 ``ggml-flagos`` artifacts."""

    def __init__(
        self,
        artifact_dir: Path,
        manifest: Mapping[str, Any],
        *,
        gguf_override: Path | None = None,
        ctx_size: int | None = None,
        startup_timeout_s: float = 600.0,
        base_url: str | None = None,
    ) -> None:
        self.artifact_dir = artifact_dir.expanduser().resolve()
        self.manifest = dict(manifest)
        self.runtime = dict(manifest["runtime"])
        compiled_context = _parse_positive_int(self.runtime["context"], "runtime.context")
        if ctx_size is not None:
            requested_context = _parse_positive_int(ctx_size, "ctx_size")
            if requested_context != compiled_context:
                raise ArtifactError(
                    f"Requested ctx_size ({requested_context}) does not match compiled Hexagon artifact context "
                    f"({compiled_context})."
                )
        super().__init__(
            backend=HEXAGON_GGML_BACKEND,
            target=manifest.get("target"),
            capacity=compiled_context,
            vocab_size=int(self.runtime.get("vocab_size") or 0) or None,
            num_layers=int(self.runtime.get("num_layers") or 0) or None,
            allocated_bytes=int((self.runtime.get("gguf") or {}).get("bytes") or 0),
            base_url=base_url or "",
        )
        self._parts_file: Path | None = None
        if not self._base_url:
            try:
                self._start_process(gguf_override=gguf_override, startup_timeout_s=startup_timeout_s)
            except BaseException:
                self.close()
                raise

    @classmethod
    def load(
        cls,
        artifact_dir: str | Path,
        *,
        gguf_override: Path | None = None,
        ctx_size: int | None = None,
        trust_verified: bool = False,
        startup_timeout_s: float = 600.0,
    ) -> HexagonGgmlServerSession:
        root = Path(artifact_dir).expanduser().resolve()
        manifest = verify_hexagon_ggml_artifact(root, verify_payloads=not trust_verified, trust_verified=trust_verified)
        return cls(
            root,
            manifest,
            gguf_override=gguf_override,
            ctx_size=ctx_size,
            startup_timeout_s=startup_timeout_s,
        )

    def _start_process(self, *, gguf_override: Path | None, startup_timeout_s: float) -> None:
        if sys.platform != "win32":
            raise ArtifactError("Hexagon ggml-flagos serving requires Windows 11 ARM64 with the Qualcomm NPU driver.")
        _check_no_competing_llama_process()
        driver_dir = _find_hexagon_driver_dir()
        catalog = self.artifact_dir / str(self.runtime.get("catalog") or "assets/npu/flagmega.cat")
        enable_script = self.artifact_dir / str(self.runtime.get("enable_script") or "assets/enable-npu.ps1")
        _check_windows_catalog_signature(catalog, enable_script)
        gguf_path = _resolve_gguf_path(self.artifact_dir, self.runtime, gguf_override)

        server_exe = self.artifact_dir / str(self.runtime["server_binary"])
        library_path = self.artifact_dir / str(self.runtime["library"])
        bin_dir = server_exe.parent
        npu_dir = library_path.parent
        parts_root = self.artifact_dir / str(self.runtime["parts_dir"])
        subparts = int(self.runtime["subparts"])

        fd, parts_tmp = tempfile.mkstemp(prefix="flagmega-hexagon-parts-", suffix=".txt")
        os.close(fd)
        self._parts_file = Path(parts_tmp)
        self._parts_file.write_text(
            "\n".join(str(parts_root / f"decode-s{idx}") for idx in range(subparts)) + "\n",
            encoding="utf-8",
        )

        port = pick_free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        env = os.environ.copy()
        env["PATH"] = f"{bin_dir};{driver_dir};{env.get('PATH', '')}"
        env["ADSP_LIBRARY_PATH"] = f"{npu_dir};{driver_dir / 'CDSP'};{driver_dir}"
        env["GGML_BACKEND_PATH"] = str(bin_dir / "ggml-flagos.dll")
        env["FLAGMEGA_RT_LIBRARY"] = str(bin_dir / "flagmega_rt.dll")
        env["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(bin_dir / "flagmega_hexagon_host.dll")
        env["FLAGOS_HEXAGON_LIBS"] = str(library_path)
        env["FLAGOS_HEXAGON_DEVICES"] = "1"
        env["FLAGOS_HEXAGON_PARTS"] = f"@{self._parts_file}"

        cpu_tensors = [str(item) for item in self.runtime.get("cpu_tensors") or ()]
        cmd = [
            str(server_exe),
            "-m",
            str(gguf_path),
            "-dev",
            "FlagOS:Hexagon:0",
            "-ngl",
            "99",
            "-t",
            str(int(self.runtime.get("threads") or 12)),
            "-b",
            str(int(self.runtime.get("batch_size") or 1024)),
            "-ub",
            str(int(self.runtime.get("ubatch_size") or 1024)),
            "-c",
            str(self.capacity),
            "-np",
            "1",
            "-fit",
            "off",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        if cpu_tensors:
            cmd.extend(["-ot", ",".join(f"{pattern}=CPU" for pattern in cpu_tensors)])
        for extra in self.runtime.get("extra_args") or ():
            cmd.append(str(extra))

        self._proc = subprocess.Popen(
            cmd,
            env=env,
            cwd=str(bin_dir.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._wait_ready(max(5.0, startup_timeout_s))

    def close(self) -> None:
        super().close()
        if self._parts_file is not None:
            with contextlib.suppress(OSError):
                self._parts_file.unlink(missing_ok=True)
            self._parts_file = None
