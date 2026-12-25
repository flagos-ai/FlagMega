# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

from flagmega.serving.arm_ggml import render_arm_ggml, verify_arm_ggml
from flagmega.serving.hexagon_ggml import HexagonGgmlServerSession, _pick_free_port


def _require_abs_path(name: str, *, is_file: bool = False) -> Path:
    raw = os.environ.get(name, "").strip()
    if not raw:
        raise ValueError(f"{name} must be set to an explicit trusted absolute path")
    path = Path(raw)
    if not path.is_absolute():
        raise ValueError(f"{name} must be an absolute path: {raw}")
    if not (path.is_file() if is_file else path.exists()):
        raise FileNotFoundError(f"{name} does not exist: {path}")
    return path


class ArmGgmlSession(HexagonGgmlServerSession):
    def __init__(self, root: str | Path, ctx_size: int | None = None) -> None:
        root_path = Path(root).resolve()
        self._gguf_path = _require_abs_path("FLAGMEGA_ARM_GGUF", is_file=True)
        self._server_path = _require_abs_path("FLAGMEGA_ARM_SERVER", is_file=True)
        self._backend_path = _require_abs_path("GGML_BACKEND_PATH", is_file=True)
        self._rt_library = _require_abs_path("FLAGMEGA_RT_LIBRARY", is_file=True)
        pin = os.environ.get("FLAGMEGA_ARM_MANIFEST_SHA256", "").strip()
        if not pin:
            raise ValueError("FLAGMEGA_ARM_MANIFEST_SHA256 must be set")
        self._requested_ctx_size = ctx_size
        manifest = verify_arm_ggml(root_path, self._gguf_path, pin)
        self._state_dir = tempfile.TemporaryDirectory(prefix="flagmega-arm-ggml-")
        self._state_path = Path(self._state_dir.name)
        try:
            render_arm_ggml(root_path, self._gguf_path, self._state_path, manifest)
            spec = {"target": "cpu-aarch64", "runtime": {"context": manifest["context"], "vocab_size": 248320}}
            super().__init__(root_path, spec, ctx_size=ctx_size, startup_timeout_s=120)
        except BaseException:
            self._state_dir.cleanup()
            raise

    def _start_process(self, *, gguf_override: Path | None, startup_timeout_s: float) -> None:
        gguf = Path(gguf_override) if gguf_override is not None else self._gguf_path
        port = _pick_free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        env = {k: v for k, v in os.environ.items() if "TOKEN" not in k.upper()}
        env.update(
            {
                "GGML_BACKEND_PATH": str(self._backend_path),
                "FLAGMEGA_RT_LIBRARY": str(self._rt_library),
                "FLAGOS_CPU_AARCH64_POOL": "file",
                "FLAGOS_CPU_AARCH64_FM_MANIFEST": str(self._state_path / "ggml-cpu.manifest"),
                "FLAGOS_CPU_AARCH64_SHARE_MAP": str(self._state_path / "share.map"),
                "FTT_MOE_SCHEDULE": "slot",
                "FTT_PREFILL_RELAXED": "1",
                "OMP_WAIT_POLICY": "passive",
                "FLAGOS_CPU_AARCH64_RDATA_POPULATE": "1",
                "FTT_PF_BYTES": "32768",
                "FTT_MOE_TAIL": "15",
                "FTT_CPU_BALANCE_TAIL": "15",
                "FLAGOS_CPU_AARCH64_FM_WORKERS": "8",
                "FLAGOS_CPU_AARCH64_PLE_WILLNEED": "0",
            }
        )
        cmd = [
            str(self._server_path),
            "--ctx-checkpoints",
            "0",
            "-m",
            str(gguf),
            "-ngl",
            "99",
            "-ot",
            ".*=FlagOS:CPU-AArch64:0",
            "-fa",
            "on",
            "-ctk",
            "bf16",
            "-ctv",
            "bf16",
            "-t",
            "8",
            "-c",
            str(self._requested_ctx_size or 2048),
            "-np",
            "1",
            "-b",
            "512",
            "-ub",
            "512",
            "-fit",
            "off",
            "--no-warmup",
            "--no-webui",
            "--no-cache-prompt",
            "--no-context-shift",
            "--no-mmproj",
            "--cache-ram",
            "0",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        self._proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=None)
        opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
        deadline = time.monotonic() + startup_timeout_s
        try:
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited early with code {self._proc.returncode}")
                try:
                    with opener.open(f"{self._base_url}/health", timeout=2.0) as resp:
                        body = json.loads(resp.read())
                        if resp.status == 200 and isinstance(body, dict) and body.get("status") == "ok":
                            return
                except (urllib_error.URLError, OSError, ValueError):
                    pass
                time.sleep(0.25)
            raise TimeoutError(f"llama-server health check timed out after {startup_timeout_s}s")
        except BaseException:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
            self._proc = None
            raise

    def info(self) -> dict[str, Any]:
        payload = dict(super().info())
        payload["backend"] = "arm-ggml"
        return payload

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._state_dir.cleanup()
