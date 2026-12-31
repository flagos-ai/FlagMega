# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hugging Face and ModelScope repository APIs."""

from __future__ import annotations

import os
import shutil
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path

from flagmega.errors import ArtifactError
from flagmega.serving.registry.hub.http import ProgressCallback


class _BaseHubClient:
    def list_files(self, repo_id: str, *, revision: str, subpath: str | None = None) -> list[str]:
        raise NotImplementedError

    def read_bytes(self, repo_id: str, file_path: str, *, revision: str) -> bytes:
        raise NotImplementedError

    def download_file(
        self,
        repo_id: str,
        file_path: str,
        destination: Path,
        *,
        revision: str,
        expected_sha256: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> tuple[int, str]:

        raise NotImplementedError


    def download_snapshot(
        self,
        repo_id: str,
        destination: Path,
        *,
        revision: str,
        allow_patterns: Sequence[str] | None = None,
        ignore_patterns: Sequence[str] | None = None,
        progress: ProgressCallback | None = None,
    ) -> bool:

        return False

    def record_download(self, repo_id: str, *, revision: str) -> None:
        """Optional hook to register a verified artifact download with the remote Hub."""
        return None

class HuggingFaceHubClient(_BaseHubClient):
    """Hugging Face Hub client (uses huggingface_hub/Xet when available, with stdlib REST fallback)."""

    def __init__(self, *, endpoint: str | None = None, token: str | None = None) -> None:
        from flagmega.serving.registry.hub.http import _DEFAULT_HF_ENDPOINT

        raw_endpoint = endpoint or os.environ.get("HF_ENDPOINT") or _DEFAULT_HF_ENDPOINT
        self.endpoint = raw_endpoint.rstrip("/")
        self.token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    def _file_url(self, repo_id: str, file_path: str, revision: str) -> str:
        quoted_rev = urllib.parse.quote(revision, safe="")
        quoted_path = urllib.parse.quote(file_path.lstrip("/"), safe="/")
        return f"{self.endpoint}/{repo_id}/resolve/{quoted_rev}/{quoted_path}"

    def _is_local_mock(self) -> bool:
        host = (urllib.parse.urlsplit(self.endpoint).hostname or "").casefold()
        return host in {"127.0.0.1", "localhost", "::1"}

    def list_files(self, repo_id: str, *, revision: str, subpath: str | None = None) -> list[str]:
        from flagmega.serving.registry.hub.http import _http_get_json_with_next

        quoted_rev = urllib.parse.quote(revision, safe="")
        suffix = f"/{urllib.parse.quote(subpath.strip('/'), safe='/')}" if subpath else ""
        next_url: str | None = f"{self.endpoint}/api/models/{repo_id}/tree/{quoted_rev}{suffix}?recursive=true"
        files: list[str] = []
        seen_urls: set[str] = set()
        while next_url and next_url not in seen_urls:
            seen_urls.add(next_url)
            entries, next_url = _http_get_json_with_next(next_url, token=self.token)
            if not isinstance(entries, list):
                raise ArtifactError(f"Unexpected Hugging Face tree response for {repo_id!r}.")
            for entry in entries:
                if isinstance(entry, Mapping) and entry.get("type", "file") == "file":
                    path = entry.get("path")
                    if isinstance(path, str) and path:
                        files.append(path)
        return sorted(set(files))

    def download_snapshot(
        self,
        repo_id: str,
        destination: Path,
        *,
        revision: str,
        allow_patterns: Sequence[str] | None = None,
        ignore_patterns: Sequence[str] | None = None,
        progress: ProgressCallback | None = None,
    ) -> bool:
        from flagmega.serving.registry.hub.http import _DOWNLOAD_WORKERS

        if self._is_local_mock():
            return False
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            return False
        if progress is not None:
            progress(f"downloading {repo_id}@{revision} via huggingface_hub", None, None, None)
        destination.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                local_dir=str(destination),
                endpoint=self.endpoint,
                token=self.token,
                allow_patterns=list(allow_patterns) if allow_patterns else None,
                ignore_patterns=list(ignore_patterns) if ignore_patterns else None,
                max_workers=_DOWNLOAD_WORKERS,
            )
        except Exception as error:
            raise ArtifactError(f"Failed to download {repo_id}@{revision}: {error}") from error
        cache_dir = destination / ".cache"
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        return True

    def read_bytes(self, repo_id: str, file_path: str, *, revision: str) -> bytes:
        from flagmega.serving.registry.hub.http import _http_get_bytes

        return _http_get_bytes(self._file_url(repo_id, file_path, revision), token=self.token)

    def download_file(
        self,
        repo_id: str,
        file_path: str,
        destination: Path,
        *,
        revision: str,
        expected_sha256: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> tuple[int, str]:
        from flagmega.serving.registry.hub.http import _http_download_file

        return _http_download_file(
            self._file_url(repo_id, file_path, revision),
            destination,
            token=self.token,
            expected_sha256=expected_sha256,
            status_label=f"downloading {file_path}",
            progress=progress,
        )

    def record_download(self, repo_id: str, *, revision: str) -> None:
        # Hugging Face counts downloads on requests to root query files such as config.json.
        from flagmega.serving.registry.hub.http import _http_head_best_effort

        _http_head_best_effort(self._file_url(repo_id, "config.json", revision), token=self.token)

class ModelScopeHubClient(_BaseHubClient):
    """ModelScope Hub client using the public REST API."""

    def __init__(self, *, endpoint: str | None = None, token: str | None = None) -> None:
        from flagmega.serving.registry.hub.http import _DEFAULT_MS_ENDPOINT

        raw_endpoint = endpoint or os.environ.get("MODELSCOPE_ENDPOINT") or _DEFAULT_MS_ENDPOINT
        self.endpoint = raw_endpoint.rstrip("/")
        self.token = token or os.environ.get("MODELSCOPE_API_TOKEN")

    def _file_url(self, repo_id: str, file_path: str, revision: str) -> str:
        quoted_rev = urllib.parse.quote(revision, safe="")
        quoted_path = urllib.parse.quote(file_path.lstrip("/"), safe="/")
        return f"{self.endpoint}/models/{repo_id}/resolve/{quoted_rev}/{quoted_path}"

    def list_files(self, repo_id: str, *, revision: str, subpath: str | None = None) -> list[str]:
        from flagmega.serving.registry.hub.http import _http_get_json

        query = {"Revision": revision, "Recursive": "True"}
        if subpath:
            query["Root"] = subpath.strip("/")
        url = f"{self.endpoint}/api/v1/models/{repo_id}/repo/files?{urllib.parse.urlencode(query)}"
        payload = _http_get_json(url, token=self.token)
        data = payload.get("Data", payload) if isinstance(payload, Mapping) else payload
        raw_files = data.get("Files", []) if isinstance(data, Mapping) else data
        if not isinstance(raw_files, list):
            raise ArtifactError(f"Unexpected ModelScope file listing response for {repo_id!r}.")
        files: list[str] = []
        for entry in raw_files:
            if not isinstance(entry, Mapping):
                continue
            if str(entry.get("Type", "blob")).casefold() in {"tree", "dir", "directory"}:
                continue
            path = entry.get("Path") or entry.get("Name")
            if isinstance(path, str) and path:
                files.append(path.lstrip("/"))
        return sorted(files)

    def read_bytes(self, repo_id: str, file_path: str, *, revision: str) -> bytes:
        from flagmega.serving.registry.hub.http import _http_get_bytes

        return _http_get_bytes(self._file_url(repo_id, file_path, revision), token=self.token)

    def download_file(
        self,
        repo_id: str,
        file_path: str,
        destination: Path,
        *,
        revision: str,
        expected_sha256: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> tuple[int, str]:
        from flagmega.serving.registry.hub.http import _http_download_file

        return _http_download_file(
            self._file_url(repo_id, file_path, revision),
            destination,
            token=self.token,
            expected_sha256=expected_sha256,
            status_label=f"downloading {file_path}",
            progress=progress,
        )

    def record_download(self, repo_id: str, *, revision: str) -> None:
        # Hugging Face counts downloads on requests to root query files such as config.json.
        from flagmega.serving.registry.hub.http import _http_head_best_effort

        _http_head_best_effort(self._file_url(repo_id, "config.json", revision), token=self.token)
