# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Configure and start the serving HTTP process."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.errors import FlagMegaError
from flagmega.serving.lifecycle.manager import (
    ModelManager,
    ServeConfig,
    ServingRequestError,
    parse_keep_alive,
)
from flagmega.serving.registry.hardware.resolve import resolve_hardware
from flagmega.serving.registry.hub.ref import parse_model_ref
from flagmega.serving.registry.store import ModelStore


def add_serve_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Register `flagmega serve` on the main FlagMega CLI parser."""
    from flagmega.serving.transport.server import _default_host_port

    default_host, default_port = _default_host_port()
    serve = subparsers.add_parser(
        "serve",
        help="Serve FlagMega artifacts with an Ollama-compatible API and automatic hardware-matched Hub downloads",
    )
    serve.add_argument(
        "model",
        nargs="?",
        help="Optional local artifact path, installed model name, or Hub repo/URL "
        "(for example owner/repo, https://huggingface.co/owner/repo, or https://modelscope.cn/models/owner/repo)",
    )
    serve.add_argument("--name", help="Optional alias to expose the initial model under in the serving API")
    serve.add_argument("--checkpoint", type=Path, help="Optional tokenizer/config directory override")
    serve.add_argument("--host", default=default_host, help=f"Bind address (default: {default_host})")
    serve.add_argument("--port", type=int, default=default_port, help=f"Bind port (default: {default_port})")
    serve.add_argument(
        "--hardware", default="auto",
        help="Exact hardware card model (auto, nvidia-rtx5060ti, nvidia-rtx5090, nvidia-h800-sxm, "
        "amd-r9700, amd-w7900, ascend-910b-24aic, iluvatar-mr100, ...)",
    )
    serve.add_argument("--device", default="auto", help="Execution device (auto, cuda:0, npu:0, cpu)")
    serve.add_argument(
        "--hub", default="auto", choices=("auto", "huggingface", "modelscope", "local"),
        help="Model hub source when resolving owner/repo references (default: auto)",
    )
    serve.add_argument("--revision", help="Remote Hub branch, tag, or commit revision")
    serve.add_argument("--token", help="Hub authentication token (defaults to HF_TOKEN / MODELSCOPE_API_TOKEN)")
    serve.add_argument(
        "--models-dir", type=Path, help="Local model store directory (default: ~/.cache/flagmega/models)",
    )
    serve.add_argument("-c", "--ctx-size", type=int, help="Optional context length limit")
    serve.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    serve.add_argument(
        "--speculative-decoding", action=argparse.BooleanOptionalAction, default=True,
        help="Use the speculative provider declared by the artifact for eligible requests (default: enabled)",
    )
    serve.add_argument(
        "--fast-load", action="store_true",
        help="Skip redundant integrity re-hashing for already-verified local artifacts at load time",
    )
    serve.add_argument("--warmups", type=int, default=3, help="Warmup steps on model load (default: 3)")
    serve.add_argument("--keep-alive", default="5m", help="Default model keep-alive duration (default: 5m)")
    serve.add_argument("--max-loaded-models", type=int, default=1, help="Maximum models kept resident in memory")
    serve.add_argument(
        "--preload", action=argparse.BooleanOptionalAction, default=True,
        help="Preload the positional model into memory at startup (default: true)",
    )
    serve.add_argument(
        "--auto-pull", action="store_true",
        help="Automatically pull remote Hub references on demand during /api/generate and /api/chat",
    )
    actions = serve.add_mutually_exclusive_group()
    actions.add_argument("--pull-only", action="store_true", help="Pull, verify, and register model, then exit")
    actions.add_argument("--list-models", action="store_true", help="List locally installed models and exit")
    actions.add_argument("--remove-model", metavar="NAME", help="Remove a locally installed model and exit")
    actions.add_argument(
        "--show-hardware", action="store_true", help="Print detected/resolved hardware profile and exit",
    )
    serve.add_argument("--json", action="store_true", dest="json_output")
    return serve

def _emit_cli_payload(payload: Mapping[str, Any], *, as_json: bool) -> None:

    if as_json:
        print(json.dumps(payload, sort_keys=True))
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))

def _cli_progress(status: str, digest: str | None, total: int | None, completed: int | None) -> None:
    if total and completed is not None:
        pct = min(100.0, completed * 100.0 / total)
        print(f"[flagmega serve] {status}: {completed}/{total} bytes ({pct:.1f}%)", file=sys.stderr, flush=True)
    else:
        print(f"[flagmega serve] {status}", file=sys.stderr, flush=True)

def run_serve_command(

    args: argparse.Namespace,
    *,
    store: ModelStore | None = None,
    manager_factory: Any = None,
) -> int:
    """Execute `flagmega serve` actions or start the Ollama-compatible HTTP server."""
    from flagmega.cli_schema import CLI_SCHEMA
    from flagmega.serving.transport.server import OllamaServer

    try:
        profile = resolve_hardware(hardware=args.hardware, device=args.device)
        keep_alive = parse_keep_alive(args.keep_alive, default=300.0)
        if args.show_hardware:
            _emit_cli_payload(
                {"schema": CLI_SCHEMA, "ok": True, "command": "serve", "hardware": profile.to_dict()},
                as_json=args.json_output,
            )
            return 0

        model_store = store or ModelStore(args.models_dir, strict_full_verify=not bool(args.fast_load))
        if args.list_models:
            models = [item.to_ollama_tag() for item in model_store.list_models()]
            _emit_cli_payload(
                {"schema": CLI_SCHEMA, "ok": True, "command": "serve", "models": models,
                 "models_dir": str(model_store.root)},
                as_json=args.json_output,
            )
            return 0

        if args.remove_model:
            deleted = model_store.delete_model(args.remove_model)
            _emit_cli_payload(
                {"schema": CLI_SCHEMA, "ok": True, "command": "serve", "deleted": deleted.name},
                as_json=args.json_output,
            )
            return 0

        config = ServeConfig(
            hardware=profile,
            device=None if args.device in (None, "", "auto") else args.device,
            ctx_size=args.ctx_size,
            cuda_graph=bool(args.cuda_graph),
            fast_load=bool(args.fast_load),
            warmups=int(args.warmups),
            default_keep_alive=keep_alive,
            max_loaded_models=max(1, int(args.max_loaded_models)),
            auto_pull=bool(args.auto_pull),
            default_hub=args.hub,
            hub_token=args.token,
            checkpoint_override=args.checkpoint,
            speculative_decoding=args.speculative_decoding,
        )
        manager = manager_factory(model_store, config) if manager_factory else ModelManager(model_store, config)
        progress_fn = None if args.json_output else _cli_progress

        if args.pull_only:
            if not args.model:
                raise ServingRequestError("--pull-only requires a model reference.")
            record = manager.pull(
                args.model,
                name=args.name,
                hub=args.hub,
                revision=args.revision,
                token=args.token,
                checkpoint=args.checkpoint,
                progress=progress_fn,
            )
            _emit_cli_payload(
                {
                    "schema": CLI_SCHEMA,
                    "ok": True,
                    "command": "serve",
                    "hardware": profile.to_dict(),
                    "model": record.to_registry_entry(),
                },
                as_json=args.json_output,
            )
            return 0

        default_model: str | None = None
        if args.model:
            existing = model_store.get_model(args.name or args.model) or model_store.get_model(args.model)
            ref = parse_model_ref(args.model, hub=args.hub, revision=args.revision)
            if ref.kind != "local" and existing is not None and existing.artifact_dir.is_dir():
                record = existing
            else:
                record = manager.pull(
                    args.model,
                    name=args.name,
                    hub=args.hub,
                    revision=args.revision,
                    token=args.token,
                    checkpoint=args.checkpoint,
                    progress=progress_fn,
                )
            default_model = record.name

        server = OllamaServer((args.host, int(args.port)), manager, default_model=default_model)
        try:
            if args.preload and default_model is not None:
                print(f"[flagmega serve] loading {default_model} on {profile.device}...", file=sys.stderr, flush=True)
                manager.ensure_loaded(default_model)
            host, port = server.server_address[:2]
            print(
                f"FlagMega Ollama-compatible server listening on http://{host}:{port} "
                f"(hardware={profile.hardware}, target={profile.target}, device={profile.device})",
                file=sys.stderr,
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            manager.close()
        return 0
    except Exception as error:
        if isinstance(error, FlagMegaError):
            error_data = error.to_data()
        else:
            error_data = {"code": "serve_error", "message": str(error), "stage": None, "node_id": None}
        if getattr(args, "json_output", False):
            print(json.dumps({"schema": CLI_SCHEMA, "ok": False, "command": "serve", "error": error_data},
                             sort_keys=True))
        else:
            print(f"flagmega serve: {error_data['message']}", file=sys.stderr)
        return 50 if isinstance(error, FlagMegaError) else 1
