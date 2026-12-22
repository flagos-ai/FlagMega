# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from flagmega.cli import main as cli_main
from flagmega.serving.hardware import resolve_hardware
from flagmega.serving.hub import HUB_INDEX_SCHEMA, HuggingFaceHubClient
from flagmega.serving.manager import ModelManager, ServeConfig
from flagmega.serving.server import OllamaServer
from flagmega.serving.store import ModelStore
from tests.serving.conftest import FakeBackend
from tests.serving.test_hub_and_store import (
    _collect_repo_bytes,
    _make_fake_executable_artifact,
    _make_tokenizer_dir,
    _start_mock_hub_server,
)


class _WordTokenizer:
    chat_template = "fake"

    def __init__(self):
        self._vocab = {
            0: "zero",
            1: "hello ",
            2: "world ",
            3: "STOP",
            4: "after ",
            5: "flagmega ",
            6: "serving ",
        }

    def encode(self, text, add_special_tokens=True):
        return [1, 2]

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        return [1, 2, len(messages)]

    def decode(self, tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return "".join(self._vocab.get(token % 7, f"t{token} ") for token in tokens)


class _ScriptedBackend(FakeBackend):
    def __init__(self, output_tokens=(1, 2, 5, 6, 3, 4)):
        super().__init__()
        self._output_tokens = list(output_tokens)
        self._cursor = 0
        self.closed = False
        self.sampling = None
        self.num_layers = 2

    def set_sampling(self, sampling):
        self.sampling = sampling

    def sample(self):
        token = self._output_tokens[self._cursor % len(self._output_tokens)]
        self._cursor += 1
        return token

    def close(self):
        self.closed = True


def _http_request(url: str, *, method: str = "GET", body: dict | None = None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type", ""), err.read().decode("utf-8")


@pytest.fixture
def ollama_env(tmp_path):
    main_root = tmp_path / "hub_main"
    _make_tokenizer_dir(main_root / "tokenizer")
    (main_root / "flagmega-hub.json").write_text(json.dumps({
        "schema": HUB_INDEX_SCHEMA,
        "default_tokenizer_path": "tokenizer",
        "variants": [
            {
                "id": "rtx5060ti-nvfp4",
                "target": "nvidia-sm120",
                "hardware": ["nvidia-rtx5060ti"],
                "quantization": "nvfp4",
                "revision": "nvidia-rtx5060ti-nvfp4",
            },
            {
                "id": "h800-bf16",
                "target": "nvidia-sm90",
                "hardware": ["nvidia-h800-sxm"],
                "quantization": "bf16",
                "revision": "nvidia-h800-sxm-bf16",
            },
        ],
    }))
    b_5060ti = _make_fake_executable_artifact(
        tmp_path / "b_5060ti", target="nvidia-sm120", hardware="nvidia-rtx5060ti", quantization="nvfp4"
    )
    b_h800 = _make_fake_executable_artifact(
        tmp_path / "b_h800", target="nvidia-sm90", hardware="nvidia-h800-sxm", quantization="bf16"
    )

    hub_server, hub_url, _ = _start_mock_hub_server({
        ("flagos/demo", "main"): _collect_repo_bytes(main_root),
        ("flagos/demo", "nvidia-rtx5060ti-nvfp4"): _collect_repo_bytes(b_5060ti),
        ("flagos/demo", "nvidia-h800-sxm-bf16"): _collect_repo_bytes(b_h800),
    })
    store = ModelStore(tmp_path / "models", strict_full_verify=False)
    profile = resolve_hardware(hardware="nvidia-rtx5060ti")
    config = ServeConfig(hardware=profile, device="cpu", cuda_graph=False, warmups=0)
    backends: list[_ScriptedBackend] = []

    def load_backend(record, cfg):
        b = _ScriptedBackend()
        backends.append(b)
        return b

    def load_tok(record, backend, cfg):
        return _WordTokenizer(), ()

    manager = ModelManager(
        store,
        config,
        backend_loader=load_backend,
        tokenizer_loader=load_tok,
        hub_client=HuggingFaceHubClient(endpoint=hub_url),
    )
    server = OllamaServer(("127.0.0.1", 0), manager)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}", hub_url, store, manager, backends
    finally:
        server.shutdown()
        server.server_close()
        manager.close()
        hub_server.shutdown()
        hub_server.server_close()


def test_ollama_lifecycle_pull_generate_chat_ps_show_delete(ollama_env):
    base, _, _, _, backends = ollama_env

    # Root, version, hardware, empty tags
    status, _, text = _http_request(f"{base}/")
    assert status == 200 and "FlagMega is running" in text

    status, _, body = _http_request(f"{base}/api/version")
    assert status == 200 and "version" in json.loads(body)

    status, _, body = _http_request(f"{base}/api/hardware")
    assert status == 200
    hw = json.loads(body)
    assert hw["target"] == "nvidia-sm120" and hw["hardware"] == "nvidia-rtx5060ti"

    status, _, body = _http_request(f"{base}/api/tags")
    assert status == 200 and json.loads(body) == {"models": []}

    # Missing model returns 404
    status, _, body = _http_request(f"{base}/api/generate", method="POST", body={"model": "flagos/demo", "prompt": "hi"})
    assert status == 404 and "not found" in json.loads(body)["error"]

    # Pull model via streaming NDJSON /api/pull
    status, ctype, body = _http_request(f"{base}/api/pull", method="POST", body={"model": "flagos/demo", "stream": True})
    assert status == 200 and "ndjson" in ctype
    events = [json.loads(line) for line in body.splitlines() if line.strip()]
    assert events[-1]["status"] == "success"

    # Tags now lists pulled model with hardware metadata
    status, _, body = _http_request(f"{base}/api/tags")
    tags = json.loads(body)["models"]
    assert len(tags) == 1
    assert tags[0]["name"] == "flagos/demo"
    assert tags[0]["details"]["target"] == "nvidia-sm120"
    assert tags[0]["details"]["hardware"] == "nvidia-rtx5060ti"

    # /api/show returns model_info
    status, _, body = _http_request(f"{base}/api/show", method="POST", body={"model": "flagos/demo"})
    assert status == 200
    show = json.loads(body)
    assert show["model_info"]["flagmega.target"] == "nvidia-sm120"
    assert show["model_info"]["flagmega.variant"] == "rtx5060ti-nvfp4"

    # Empty prompt preloads model into /api/ps
    status, _, body = _http_request(
        f"{base}/api/generate", method="POST", body={"model": "flagos/demo", "prompt": "", "stream": False}
    )
    assert status == 200 and json.loads(body)["done_reason"] == "load"
    status, _, body = _http_request(f"{base}/api/ps")
    running = json.loads(body)["models"]
    assert len(running) == 1 and running[0]["name"] == "flagos/demo"

    # Non-streaming /api/generate with stop sequence trims before STOP and sets done_reason=stop
    status, _, body = _http_request(
        f"{base}/api/generate",
        method="POST",
        body={
            "model": "flagos/demo",
            "prompt": "hello",
            "stream": False,
            "options": {"num_predict": 6, "stop": ["STOP"], "temperature": 0.5, "seed": 42},
        },
    )
    assert status == 200
    gen = json.loads(body)
    assert gen["done"] is True
    assert gen["done_reason"] == "stop"
    assert "STOP" not in gen["response"]
    assert "hello" in gen["response"] and "flagmega" in gen["response"]
    assert gen["prompt_eval_count"] == 2
    assert gen["eval_count"] >= 4
    assert backends[0].sampling.temperature == 0.5 and backends[0].sampling.seed == 42

    # Streaming /api/chat returns NDJSON chunks ending with done=true
    status, ctype, body = _http_request(
        f"{base}/api/chat",
        method="POST",
        body={
            "model": "flagos/demo",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "options": {"num_predict": 3},
        },
    )
    assert status == 200 and "ndjson" in ctype
    chunks = [json.loads(line) for line in body.splitlines() if line.strip()]
    assert chunks[-1]["done"] is True
    assert any(not chunk["done"] and chunk["message"]["content"] for chunk in chunks)

    # OpenAI-compatible /v1/models and /v1/chat/completions (non-streaming and SSE streaming)
    status, _, body = _http_request(f"{base}/v1/models")
    assert status == 200 and json.loads(body)["data"][0]["id"] == "flagos/demo"

    status, _, body = _http_request(
        f"{base}/v1/chat/completions",
        method="POST",
        body={"model": "flagos/demo", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3},
    )
    assert status == 200
    oai = json.loads(body)
    assert oai["object"] == "chat.completion" and oai["choices"][0]["message"]["content"]

    status, ctype, body = _http_request(
        f"{base}/v1/chat/completions",
        method="POST",
        body={"model": "flagos/demo", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "stream": True},
    )
    assert status == 200 and "text/event-stream" in ctype and "data: [DONE]" in body

    # Unload via keep_alive=0
    status, _, body = _http_request(
        f"{base}/api/generate",
        method="POST",
        body={"model": "flagos/demo", "prompt": "", "keep_alive": 0, "stream": False},
    )
    assert status == 200 and json.loads(body)["done_reason"] == "unload"
    assert backends[0].closed is True
    status, _, body = _http_request(f"{base}/api/ps")
    assert json.loads(body)["models"] == []

    # Delete model via DELETE /api/delete
    status, _, body = _http_request(f"{base}/api/delete", method="DELETE", body={"model": "flagos/demo"})
    assert status == 200
    status, _, body = _http_request(f"{base}/api/tags")
    assert json.loads(body)["models"] == []


def test_flagmega_serve_cli_actions(tmp_path, capsys):
    assert cli_main(["serve", "--show-hardware", "--hardware", "nvidia-rtx5060ti", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["hardware"]["target"] == "nvidia-sm120"
    assert payload["hardware"]["hardware"] == "nvidia-rtx5060ti"

    models_dir = tmp_path / "cli_models"
    assert cli_main(["serve", "--list-models", "--models-dir", str(models_dir), "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["ok"] is True and listed["models"] == []
