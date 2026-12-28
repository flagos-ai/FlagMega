# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""HTTP transport, redirects and download helpers for model repositories."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from flagmega.errors import ArtifactError

HUB_INDEX_SCHEMA = "flagmega.hub-index/v1"

HUB_INDEX_FILENAME = "flagmega-hub.json"

_TOKENIZER_FILENAMES = frozenset({
    "config.json",
    "genai_config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "chat_template.jinja",
})

_IGNORED_BRANCH_FILES = frozenset({".gitattributes", ".gitignore", "README.md", HUB_INDEX_FILENAME})

_DEFAULT_HF_ENDPOINT = "https://huggingface.co"

_DEFAULT_MS_ENDPOINT = "https://modelscope.cn"

_CHUNK_BYTES = 1024 * 1024

_USER_AGENT = "FlagMega-Serve/1.0"

_NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')

_DOWNLOAD_WORKERS = 8

ProgressCallback = Callable[[str, str | None, int | None, int | None], None]

class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip auth headers when redirecting across origins (for example HF -> CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        old_host = urllib.parse.urlsplit(req.full_url).netloc
        new_host = urllib.parse.urlsplit(newurl).netloc
        if old_host != new_host:
            redirected.remove_header("Authorization")
            redirected.remove_header("authorization")
        return redirected

def _http_headers(token: str | None = None) -> dict[str, str]:
    headers = {"User-Agent": _USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers

def _http_get_bytes(url: str, *, token: str | None = None, timeout: float = 30.0) -> bytes:
    from flagmega.serving.registry.hub.ref import _HTTP_OPENER

    request = urllib.request.Request(url, headers=_http_headers(token))
    try:
        with _HTTP_OPENER.open(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        raise ArtifactError(f"HTTP {error.code} fetching {url}: {error.reason}") from error
    except urllib.error.URLError as error:
        raise ArtifactError(f"Network error fetching {url}: {error.reason}") from error

def _http_head_best_effort(url: str, *, token: str | None = None, timeout: float = 5.0) -> None:
    """Issue a best-effort HEAD request (e.g. for Hub download stats); never raises."""
    from flagmega.serving.registry.hub.ref import _HTTP_OPENER

    request = urllib.request.Request(url, headers=_http_headers(token), method="HEAD")
    try:
        with _HTTP_OPENER.open(request, timeout=timeout):
            pass
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, TimeoutError):
        return

def _http_get_json_with_next(
    url: str, *, token: str | None = None, timeout: float = 30.0,
) -> tuple[Any, str | None]:
    from flagmega.serving.registry.hub.ref import _HTTP_OPENER

    request = urllib.request.Request(url, headers=_http_headers(token))
    try:
        with _HTTP_OPENER.open(request, timeout=timeout) as response:
            payload = response.read()
            link = response.headers.get("Link") or ""
    except urllib.error.HTTPError as error:
        raise ArtifactError(f"HTTP {error.code} fetching {url}: {error.reason}") from error
    except urllib.error.URLError as error:
        raise ArtifactError(f"Network error fetching {url}: {error.reason}") from error
    try:
        parsed = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ArtifactError(f"Invalid JSON response from {url}: {error}") from error
    match = _NEXT_LINK_RE.search(link)
    next_url = urllib.parse.urljoin(url, match.group(1)) if match else None
    return parsed, next_url

def _http_get_json(url: str, *, token: str | None = None, timeout: float = 30.0) -> Any:
    parsed, _ = _http_get_json_with_next(url, token=token, timeout=timeout)
    return parsed

def _http_download_file(
    url: str,
    destination: Path,
    *,
    token: str | None = None,
    expected_sha256: str | None = None,
    status_label: str | None = None,
    progress: ProgressCallback | None = None,
    timeout: float = 60.0,
) -> tuple[int, str]:
    from flagmega.serving.registry.hub.ref import _HTTP_OPENER

    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers=_http_headers(token))
    hasher = hashlib.sha256()
    completed = 0
    label = status_label or f"downloading {destination.name}"
    try:
        with _HTTP_OPENER.open(request, timeout=timeout) as response:
            raw_length = response.headers.get("Content-Length")
            total = int(raw_length) if raw_length and raw_length.isdigit() else None
            if progress is not None:
                progress(label, expected_sha256, total, 0)
            with destination.open("wb") as handle:
                while True:
                    chunk = response.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    handle.write(chunk)
                    hasher.update(chunk)
                    completed += len(chunk)
                    if progress is not None:
                        progress(label, expected_sha256, total, completed)
    except urllib.error.HTTPError as error:
        raise ArtifactError(f"HTTP {error.code} downloading {url}: {error.reason}") from error
    except urllib.error.URLError as error:
        raise ArtifactError(f"Network error downloading {url}: {error.reason}") from error

    digest = hasher.hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.casefold():
        destination.unlink(missing_ok=True)
        raise ArtifactError(
            f"SHA-256 mismatch for {destination.name}: expected {expected_sha256}, got {digest}."
        )
    return completed, digest
