# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable human/agent command-line interface for FlagMega."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from flagmega.artifacts import load_artifact
from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.hosting.commands.checkpoints import _summary
from flagmega.hosting.commands.response import _ok
from flagmega.runtime import load as load_runtime


def _handle_artifact_verify(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.artifacts.reader import read_artifact_manifest
    from flagmega.hosting.compiler_host import default_compiler_host
    from flagmega.serving.arm_ggml import has_arm_ggml, verify_configured_arm_ggml
    from flagmega.serving.hexagon_ggml import is_hexagon_ggml_manifest, verify_hexagon_ggml_artifact

    path = Path(args.path).expanduser().resolve()
    if has_arm_ggml(path):
        bundle = verify_configured_arm_ggml(path)
        return _ok(
            "artifact.verify", input_semantic_hash=bundle.module.semantic_hash,
            artifact=bundle.artifact, provider_manifest=bundle.provider, module=_summary(bundle.module),
        )
    descriptor = read_artifact_manifest(path)
    if is_hexagon_ggml_manifest(descriptor):
        manifest = verify_hexagon_ggml_artifact(args.path, verify_payloads=True)
        return _ok(
            "artifact.verify",
            input_semantic_hash=manifest.get("artifact_semantic_hash"),
            artifact=manifest,
            module=None,
        )
    backend = None
    if descriptor.get("flagmega_artifact_version") in (2, 3) and descriptor.get("status") == "executable":
        registry = default_compiler_host().codegen_backends
        name = descriptor.get("codegen_backend")
        if isinstance(name, str) and name in registry.names:
            backend = registry.get(name)
    manifest, module = load_artifact(args.path, backend=backend)
    return _ok(
        "artifact.verify",
        input_semantic_hash=module.semantic_hash,
        artifact=manifest,
        module=_summary(module),
    )


def _handle_artifact_refresh(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.artifacts import refresh_artifact_codegen
    from flagmega.hosting.compiler_host import default_compiler_host

    artifact = refresh_artifact_codegen(
        args.path, target=args.target, input_ir=args.input,
        backend=default_compiler_host().codegen_backends.get(args.codegen_backend),
    )
    return _ok(
        "artifact.refresh-codegen", output=str(artifact), target=args.target, codegen_backend=args.codegen_backend,
    )


def _handle_artifact_run(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import torch
    except ImportError as error:
        raise RuntimeContractError("Artifact CLI run requires PyTorch tensor serialization.") from error
    dump_ttgir = getattr(args, "dump_ttgir", None)
    device = _artifact_run_device(args.device, torch)
    inputs = tuple(torch.load(path, map_location=device, weights_only=True) for path in args.inputs)
    if args.steps <= 0:
        raise RuntimeContractError("Artifact run --steps must be positive.")
    from flagmega.runtime import MultiBucketCallGraphRuntime

    runtime = load_runtime(args.path, device=device)
    try:
        if dump_ttgir is not None:
            import os

            from flagmega.analyze.ttgir import supports_ttgir

            target = str(runtime.manifest.get("target", ""))
            if not supports_ttgir(target):
                raise ArtifactError(f"TTGIR evidence is unavailable for {target!r} (Triton NPU backend).")
            os.environ["TRITON_KERNEL_DUMP"] = "1"
            os.environ["TRITON_DUMP_DIR"] = str((Path(dump_ttgir) / "raw").resolve())
        if hasattr(runtime, "run_cli_steps"):
            if len(inputs) not in {1, args.steps}:
                raise RuntimeContractError(
                    "Stateful artifact expects one reusable input tensor or exactly "
                    f"--steps tensors, got {len(inputs)} inputs for {args.steps} steps."
                )
            step_inputs = inputs * args.steps if len(inputs) == 1 else inputs
            serialized_output = runtime.run_cli_steps(step_inputs)
        elif hasattr(runtime, "create_state"):
            raise RuntimeContractError(
                f"Stateful runtime {type(runtime).__name__!r} does not implement run_cli_steps()."
            )
        else:
            if args.steps != 1:
                raise RuntimeContractError("Stateless artifacts only support --steps 1.")
            if isinstance(runtime, MultiBucketCallGraphRuntime):
                outputs = tuple(output.detach().cpu() for output in runtime.run(*inputs))
                serialized_output = outputs[0] if len(outputs) == 1 else outputs
            elif len(inputs) == len(getattr(runtime, "external_arguments", ())) and hasattr(runtime, "run_into"):
                serialized_output = _run_raw_tir_artifact(runtime, inputs, torch)
            elif hasattr(runtime, "run"):
                runtime.prepare(*inputs)
                result = runtime.run(*inputs)
                serialized_output = (
                    tuple(value.detach().cpu() for value in result) if isinstance(result, tuple)
                    else result.detach().cpu()
                )
            else:
                serialized_output = _run_raw_tir_artifact(runtime, inputs, torch)
        # The FlagCX context replaces the CUDA-side state used by the caller's
        # NCCL process group.  Do not issue a second NCCL barrier here: the
        # generated cooperative kernel already synchronizes its participating
        # ranks, and rank zero serializes only after its own stream is idle.
        rank = _artifact_run_rank()
        output_path = Path(args.output)
        if rank is None or rank == 0:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(serialized_output, output_path)
        ttgir = None
        if dump_ttgir is not None and (rank is None or rank == 0):
            from flagmega.analyze.ttgir import collect_ttgir_evidence, write_ttgir_evidence

            raw = Path(dump_ttgir) / "raw"
            evidence = collect_ttgir_evidence(args.path, raw)
            ttgir = write_ttgir_evidence(evidence, dump_ttgir, dump_dir=raw)
        result = _ok(
            "artifact.run",
            input_semantic_hash=runtime.ir_module.semantic_hash,
            outputs=[str(output_path)],
            device=device,
            steps=args.steps,
            prepare_count=runtime.prepare_count,
            resources=runtime.resource_report,
            **({"ttgir": ttgir} if ttgir is not None else {}),
        )
        return result
    finally:
        # Release FlagCX even when a validation, compilation, or launch
        # error aborts this rank.  The process group ownership policy in
        # communication.py decides whether the caller group is retained.
        runtime.close(synchronize=False)


def _handle_artifact_precompile_cubins(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.serving.publish import precompile_artifact_cubins

    summary = precompile_artifact_cubins(
        args.path, device=args.device, trust_verified=bool(args.fast_load),
    )
    return _ok("artifact.precompile-cubins", **summary.to_dict())


def _handle_artifact_export_serve(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.artifacts.reader import read_artifact_manifest
    from flagmega.serving.publish import precompile_artifact_cubins
    from flagmega.serving.serve_export import export_serve_artifact, is_unpacked_hexagon_runtime_bundle

    src = Path(args.path).expanduser().resolve()
    cubin_manifest = src / "assets" / "cubins" / "manifest.json"
    if args.precompile_cubins and not is_unpacked_hexagon_runtime_bundle(src) and not cubin_manifest.is_file():
        src_manifest = read_artifact_manifest(src)
        if str(src_manifest.get("codegen_backend") or "triton") != "cpp":
            precompile_artifact_cubins(src, device=args.device, trust_verified=bool(args.fast_load))
    export_kwargs: dict[str, Any] = {}
    if args.prefill_artifact:
        export_kwargs["prefill_artifacts"] = tuple(args.prefill_artifact)
    for attr, key in (
        ("hardware", "hardware"),
        ("quantization", "quantization"),
        ("gguf", "gguf_path"),
        ("gguf_sha256", "gguf_sha256"),
        ("model_family", "model_family"),
        ("parameter_size", "parameter_size"),
        ("dflash2_checkpoint", "dflash2_checkpoint"),
        ("dflash2_vocab", "dflash2_vocab"),
    ):
        value = getattr(args, attr, None)
        if value is not None:
            export_kwargs[key] = value
    if not bool(getattr(args, "hardlink_gguf", True)):
        export_kwargs["hardlink_gguf"] = False
    result = export_serve_artifact(
        src, args.output, device=args.device, verify=True, trust_verified=bool(args.fast_load), **export_kwargs,
    )
    return _ok("artifact.export-serve", **result.to_dict())


def _handle_artifact_build_hexagon(args: argparse.Namespace) -> dict[str, Any]:
    import contextlib
    import os

    from flagmega.hosting.hexagon_build import ModelSpec, build

    gguf_path = Path(args.gguf).expanduser().resolve()
    if not gguf_path.is_file():
        raise ArtifactError(f"GGUF model file not found: {gguf_path}")
    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        raise ArtifactError(f"Hexagon model recipe file not found: {model_path}")
    prev_require = os.environ.get("FLAGMEGA_HEXAGON_REQUIRE_KERNELS")
    if prev_require is None:
        os.environ["FLAGMEGA_HEXAGON_REQUIRE_KERNELS"] = "1"
    try:
        spec = ModelSpec.load(model_path)
        out_dir = Path(args.out).expanduser().resolve()
        with contextlib.redirect_stdout(sys.stderr):
            library = build(
                spec,
                gguf_path,
                out_dir,
                target=args.target,
                context=args.context,
                force=bool(args.force),
                keep_weights=bool(args.keep_weights),
            )
    finally:
        if prev_require is None:
            os.environ.pop("FLAGMEGA_HEXAGON_REQUIRE_KERNELS", None)
    return _ok(
        "artifact.build-hexagon",
        model=spec.name,
        target=args.target,
        context=int(args.context or spec.context),
        library=str(library),
        parts_file=str(out_dir / "parts.txt"),
        subparts=len(spec.parts),
    )


def _handle_artifact_publish(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.serving.publish import publish_artifact_to_hub

    token = args.token
    if not token and args.token_file:
        token = Path(args.token_file).expanduser().read_text(encoding="utf-8").strip()
    publish_kwargs: dict[str, Any] = {
        "repo_id": args.repo,
        "hardware": args.hardware,
        "quantization": args.quantization,
        "model_name": args.model_name,
        "branch": args.branch,
        "checkpoint": args.checkpoint,
        "tokenizer_repo": args.tokenizer_repo,
        "min_vram_gb": args.min_vram_gb,
        "flagtree_ref": args.flagtree_ref,
        "private": bool(args.private),
        "endpoint": args.endpoint,
        "token": token,
        "staging_dir": args.staging_dir,
        "num_workers": int(args.workers),
        "verify": True,
        "device": args.device,
        "dry_run": bool(args.dry_run),
    }
    if args.prefill_artifact:
        publish_kwargs["prefill_artifacts"] = tuple(args.prefill_artifact)
    result = publish_artifact_to_hub(args.path, **publish_kwargs)
    return _ok("artifact.publish", **result.to_dict())


def _artifact_run_rank() -> int | None:
    """Return the torchrun rank when the CLI is launched in distributed mode."""
    import os

    raw = os.environ.get("RANK")
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError as error:
        raise RuntimeContractError(f"RANK must be an integer, got {raw!r}.") from error


def _run_raw_tir_artifact(runtime, inputs, torch):
    from flagmega.runtime.core.module import _torch_dtype

    arguments = runtime.external_arguments
    if len(inputs) != len(arguments):
        raise RuntimeContractError(
            f"TIR entry expects {len(arguments)} external buffers, got {len(inputs)}."
        )
    for argument, value in zip(arguments, inputs, strict=True):
        if argument.get("runtime_value_kind") == "scalar":
            continue
        buffer = runtime.buffer_plan.buffer_map[argument["buffer"]]
        extent = buffer.physical_access_span.end.maximum
        if (extent is None or not isinstance(value, torch.Tensor)
                or value.dtype != _torch_dtype(torch, buffer.dtype)
                or value.numel() * value.element_size() < extent):
            raise RuntimeContractError(f"TIR external buffer {buffer.id!r} has an invalid dtype or extent.")
    runtime.prepare(*inputs)
    runtime.run_into(*inputs)
    return tuple(value.detach().cpu() for argument, value in zip(arguments, inputs, strict=True)
                 if argument.get("role") == "result")


def _initialize_gcu_device(torch):
    """Import torch_gcu before ``artifact run`` deserializes inputs to GCU.

    The runtime HAL runs ``prepare_process_environment`` after the artifact is
    loaded, while the CLI loads its ``--input`` tensors first.  Import the
    extension here so ``torch.load(map_location="gcu:N")`` has the GCU device
    registration/serialization hooks, and apply the same int64 default the
    HAL uses before the import.
    """
    from flagmega.runtime.core.device_backend import initialize_gcu_runtime

    try:
        return initialize_gcu_runtime(torch)
    except ImportError as error:
        raise RuntimeContractError("Running a GCU artifact requires torch_gcu.") from error


def _artifact_run_device(requested: str, torch) -> str:
    """Resolve the default accelerator device to each torchrun worker's local rank."""
    import os

    from flagmega.runtime.core.device_backend import device_namespace

    kind = requested.partition(":")[0]
    if kind == "npu":
        try:
            namespace = device_namespace(torch, requested)
        except ImportError as error:
            raise RuntimeContractError("Running an NPU artifact requires torch_npu.") from error
    elif kind == "gcu":
        namespace = _initialize_gcu_device(torch)
    elif kind == "cuda":
        namespace = torch.cuda
    else:
        return requested
    if _artifact_run_rank() is None or requested != f"{kind}:0":
        return requested
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is None:
        return requested
    try:
        index = int(local_rank)
    except ValueError as error:
        raise RuntimeContractError(
            f"LOCAL_RANK must be an integer, got {local_rank!r}."
        ) from error
    if namespace is None:
        raise RuntimeContractError(
            f"Running a {kind.upper()} artifact requires torch_{kind}."
        )
    count = int(namespace.device_count())
    if index < 0 or index >= count:
        raise RuntimeContractError(
            f"LOCAL_RANK {index} is outside the visible {kind.upper()} device range "
            f"[0, {count})."
        )
    return f"{kind}:{index}"
