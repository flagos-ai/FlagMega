# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Direct FlagMega Prefill and Decode for Qwen4 W4A16."""

import argparse
import contextlib
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

from flagmega.serving.backend import ArtifactBackend
from flagmega.serving.chat import load_tokenizer
from flagmega.serving.engine import TextGenerationEngine

_MR100_ARTIFACT_SHA256 = "75d0d3f85bc0fee5548a55670d6c903857d77a801d1f4f34f7cb4901c73e602b"
_MR100_PREFILL_TOKENS = 2048
_MR100_EXPECTED_REGISTERED = 240


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _native_prefill_context(args):
    tuned = getattr(args, "mr100_tuned_lib", None)
    lib_path = tuned or args.mr100_prefill_lib
    option = "--mr100-tuned-lib" if tuned else "--mr100-prefill-lib"
    if lib_path is None:
        return contextlib.nullcontext()
    if args.fixture_cpu or args.artifact is None:
        raise ValueError(f"{option} requires --artifact and cannot be used with --fixture-cpu")
    if not lib_path.is_absolute() or not lib_path.is_file():
        raise ValueError(f"{option} must be an existing absolute local file: {lib_path}")
    manifest_path = args.artifact / "artifact.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing artifact manifest: {manifest_path}")
    digest = _sha256_file(manifest_path)
    if digest != _MR100_ARTIFACT_SHA256:
        raise ValueError(
            f"Unsupported artifact.json SHA256 for {option}: {digest} != {_MR100_ARTIFACT_SHA256}"
        )
    import flagmega.runtime.backends.triton.mr100

    native = flagmega.runtime.backends.triton.mr100.native_prefill
    if tuned:
        return native(lib_path, qsa_decode=True, hc_decode=True, attention=True)
    return native(lib_path)


def _require_tuned_bindings(stats):
    a, q, h = stats.attention, stats.qsa_decode, stats.hc_decode
    if a is None or (a.gdn.registered, a.qsa.registered) != (30, 10) or a.prepare_skips:
        raise RuntimeError(f"MR100 GDN/QSA prefill bindings incomplete: {a}")
    if q is None or (q.idx_registered, q.pv_registered) != (10, 10) or q.fallbacks:
        raise RuntimeError(f"MR100 QSA decode bindings incomplete: {q}")
    if h is None or h.registered_chains != 120 or h.interrupted_chains or h.fallbacks:
        raise RuntimeError(f"MR100 HC decode chains incomplete: {h}")
    if stats.registered != _MR100_EXPECTED_REGISTERED:
        raise RuntimeError(f"MR100 dense/MoE bindings incomplete: {stats.registered}")


def _attention_hits(stats):
    a = stats.attention
    return a.gdn.launched, a.qsa.launched


def _require_native_prefill(stats, ids):
    if stats is None or len(ids) < _MR100_PREFILL_TOKENS:
        return
    if stats.registered != _MR100_EXPECTED_REGISTERED or stats.launched == 0:
        raise RuntimeError(
            f"MR100 native prefill did not engage for {len(ids)} tokens: "
            f"registered={stats.registered}, launched={stats.launched}, "
            f"skip_reason={stats.skip_reason}"
        )


def load(args):
    if args.fixture_cpu:
        from qwen4_w4a16 import Qwen4W4Backend

        return Qwen4W4Backend(args.fixture_cpu, device="cpu", capacity=256, chunk=4)
    if not (getattr(torch, "corex", False) and torch.cuda.is_available()):
        raise RuntimeError("A visible CoreX GPU is required")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one idle MR100 through CUDA_VISIBLE_DEVICES")
    backend = ArtifactBackend.load(args.artifact, device="cuda:0", cuda_graph=True)
    try:
        model = backend.model
        if (model.ir_module.metadata.get("numerical_contract") != "qwen4-gguf-w4a16-g32"
                or backend.num_layers != 40 or not callable(getattr(model, "prefill_into", None))
                or tuple(model.bucket_ids) != ("decode", "prefill")):
            raise ValueError("Expected a complete 40-layer W4A16 dual-bucket artifact")
    except Exception:
        backend.close()
        raise
    return backend


@torch.inference_mode()
def compare_prefill(backend, ids):
    """Replay precisely the same input in both modes before timing generation."""
    if not 2 <= len(ids) <= backend.capacity:
        raise ValueError("Comparison requires at least two prompt tokens within capacity")
    backend.prefill(ids)
    backend.synchronize()
    batched = backend.logits.detach().float().clone()
    batched_id = backend.sample()
    if backend.length != len(ids):
        raise RuntimeError("Prefill position mismatch")
    backend.reset()
    for token in ids:
        backend.append(token)
    backend.synchronize()
    sequential = backend.logits.detach().float()
    sequential_id = backend.sample()
    if backend.length != len(ids) or batched_id != sequential_id:
        raise RuntimeError(f"Prefill differs from serial replay at {len(ids)} tokens: {batched_id} vs {sequential_id}")
    if not torch.isfinite(batched).all() or not torch.isfinite(sequential).all():
        raise RuntimeError("Non-finite logits")
    torch.testing.assert_close(batched, sequential, rtol=0.01, atol=0.003)
    delta = (batched - sequential).abs().max().item()
    backend.reset()
    return {"max_abs_logits_diff": delta, "greedy_id": batched_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--artifact", type=Path, help="Verified FlagMega dual-bucket directory")
    backend.add_argument("--fixture-cpu", type=Path, help="Two-layer synthetic GGUF for regression only")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ids", type=json.loads, help="JSON array of input token IDs")
    source.add_argument("--ids-file", type=Path, help="Whitespace-separated prompt token IDs")
    parser.add_argument("--repeat", type=int, default=1, help="Reset KV and recurrent state before each repeat")
    source.add_argument("--prompt", help="User message for the local tokenizer")
    parser.add_argument("--tokenizer", type=Path, help="Local original HF tokenizer and config")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--check-prefill", action="store_true", help="Compare last logits with sequential replay")
    native = parser.add_mutually_exclusive_group()
    native.add_argument(
        "--mr100-tuned-lib",
        type=Path,
        help="MR100 combined library for dense/MoE/GDN/QSA prefill and QSA/HC decode",
    )
    native.add_argument(
        "--mr100-prefill-lib",
        type=Path,
        help="Opt-in absolute path to MR100 native prefill shared library",
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.ids_file is not None:
        args.ids = [int(token) for token in args.ids_file.read_text().split()]
    if args.prompt is not None and not args.tokenizer:
        parser.error("--prompt requires --tokenizer")
    if args.prompt is None and not isinstance(args.ids, list):
        parser.error("--ids must be a JSON list")
    if args.artifact and not args.tokenizer and not args.ignore_eos:
        parser.error("Provide --tokenizer for EOS handling or select --ignore-eos")
    with _native_prefill_context(args) as stats:
        _run(args, stats)


def _run(args, stats):
    started = time.perf_counter()
    b = load(args)
    print(f"Backend ready in {time.perf_counter() - started:.2f}s, capacity={b.capacity}", file=sys.stderr)
    try:
        if args.mr100_tuned_lib:
            _require_tuned_bindings(stats)
        ids, eos = args.ids, (b.config.eos_token_id,) if args.fixture_cpu else ()
        tokenizer = None
        if args.tokenizer:
            tokenizer, eos = load_tokenizer(args.tokenizer, b)
        if args.prompt is not None:
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": args.prompt}], tokenize=True,
                add_generation_prompt=True, enable_thinking=False, return_dict=False,
            )
            if isinstance(ids, dict) or hasattr(ids, "keys"):
                ids = ids["input_ids"]
        comparison = compare_prefill(b, ids) if args.check_prefill else None
        if args.check_prefill:
            _require_native_prefill(stats, ids)
        engine = TextGenerationEngine(b, eos_token_ids=eos)
        for iteration in range(args.repeat):
            if iteration:
                engine.reset()
            if args.mr100_tuned_lib:
                before_gdn, before_qsa = _attention_hits(stats)
            result = engine.generate(ids, max_new_tokens=args.max_new_tokens, ignore_eos=args.ignore_eos)
            _require_native_prefill(stats, ids)
            if args.mr100_tuned_lib:
                _require_tuned_bindings(stats)
                gdn, qsa = _attention_hits(stats)
                chunks = len(ids) // _MR100_PREFILL_TOKENS
                if (gdn - before_gdn, qsa - before_qsa) != (30 * chunks, 10 * chunks):
                    raise RuntimeError("Unexpected MR100 GDN/QSA launch count for full prefill chunks")
            record = result.to_dict()
            record["iteration"] = iteration + 1
            if comparison is not None:
                record["prefill_check"] = comparison
            record.update(device=str(b.device), layers=b.num_layers, context_consumed=b.length)
            if args.fixture_cpu:
                record.update(backend="flagmega-ir-reference", prefill_chunks=b.chunk_lengths)
            else:
                record.update(backend="flagmega-artifact", prefill_limit=b.model.max_prefill_tokens)
            if stats is not None:
                record["native_prefill"] = dataclasses.asdict(stats)
            if tokenizer is not None:
                record["text"] = tokenizer.decode(result.token_ids, skip_special_tokens=True)
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)
    finally:
        b.close()


if __name__ == "__main__":
    main()
