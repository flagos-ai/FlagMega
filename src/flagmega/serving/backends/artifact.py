# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-sequence artifact serving with legacy, Ragged and host-staged entry bindings.

A second Artifact compiled for a fixed token chunk can be attached: it then
consumes the whole chunks of an uncached prompt through ``backend.prefill`` and
the one-token scan covers only the tail. CPU worker-team artifacts load through
the legacy binding with an explicit ``worker_count``."""

import ctypes as ctypes
import hashlib
import json
import os as os
import time
from pathlib import Path

from flagmega.runtime.hal import device_namespace
from flagmega.serving.backends.requests import ArtifactBackendRequests
from flagmega.serving.backends.setup import ArtifactBackendSetup
from flagmega.serving.core.device_affinity import _bind_numa_memory as _bind_numa_memory
from flagmega.serving.core.device_affinity import _bind_pcie_local_cpu_affinity as _bind_pcie_local_cpu_affinity
from flagmega.serving.core.device_affinity import _parse_cpulist as _parse_cpulist
from flagmega.serving.core.sampling import SamplingConfig
from flagmega.serving.engine.ragged import is_ragged_runtime

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

_DEFAULT_SAMPLING = SamplingConfig()


class ArtifactBackend(ArtifactBackendSetup, ArtifactBackendRequests):
    def __init__(self, model, *, sampling=_DEFAULT_SAMPLING, cuda_graph=True, warmups=3,
                 prefill_model=None):

        import torch
        self.model = model
        self.device = torch.device(model.device)
        self._validate_sampling(sampling)
        self.sampling = sampling
        self.graph = None
        self.length = 0
        self.closed = False
        self._has_logits = False
        self.load_ms = 0.0
        self._ragged = None
        self._host_staged = False
        self.speculative_session = None
        self._use_cuda_graph = bool(cuda_graph)
        self.input_ids = None
        self._alt_token = None
        self._token_value_on_device = None
        self._history = []
        _bind_pcie_local_cpu_affinity(self.device)
        if cuda_graph and self.device.type != "cuda":
            raise ValueError("CUDA graph execution requires a CUDA device; select eager explicitly")
        if warmups < 0:
            raise ValueError("warmups must be nonnegative")
        if is_ragged_runtime(model):
            self._initialize_ragged(cuda_graph, warmups)
        elif getattr(model, "result_kind", None) == "host_staged_logits_token_state":
            self._initialize_host_staged(cuda_graph, warmups)
        else:
            self._initialize_legacy(cuda_graph, warmups)
        self.prefill_model = None
        if prefill_model is not None:
            self._attach_prefill(prefill_model)


    @property
    def supports_incremental_prefill(self):
        return self._ragged is not None or (
            self._host_staged and callable(getattr(self.model, "prefill_into", None))
        )

    @property
    def supports_prefix_reuse(self):
        if self._host_staged:
            return False
        return self._ragged is None or not self._ragged.recurrent

    @property
    def prefix_checkpoint_interval(self):
        return getattr(self.model, "prefix_checkpoint_interval", 0) if self._host_staged else 0

    @property
    def prefill_checkpoint_block_sizes(self):
        return getattr(self.model, "prefill_checkpoint_block_sizes", ()) if self._host_staged else ()

    @property
    def buckets_used(self):
        return {} if self._ragged is None else self._ragged.buckets_used

    @classmethod
    def load(cls, artifact, *, device="cuda:0", frozen_native=None, trust_verified=False,
             worker_count=None, prefill_artifact=None, speculative_decoding=False, **kwargs):
        from flagmega.runtime import load

        if torch is not None:
            try:
                affinity_device = torch.device(device)
            except (TypeError, ValueError, RuntimeError):
                pass
            else:
                _bind_pcie_local_cpu_affinity(affinity_device)
        started = time.perf_counter()
        load_kwargs = {"device": device}
        if frozen_native is not None:
            load_kwargs["frozen_native"] = frozen_native
        if trust_verified:
            load_kwargs["trust_verified"] = True
        if worker_count is not None and _worker_team_artifact(artifact):
            load_kwargs["worker_count"] = worker_count
        model = load(artifact, **load_kwargs)
        elapsed = (time.perf_counter() - started) * 1000
        prefill_model = None
        if prefill_artifact is not None:
            prefill_options = ({"worker_count": worker_count}
                               if worker_count is not None and _worker_team_artifact(prefill_artifact) else {})
            try:
                prefill_model = load(prefill_artifact, device=device, **prefill_options)
            except BaseException:
                model.close()
                raise
        try:
            if prefill_model is not None:
                result = cls(model, prefill_model=prefill_model, **kwargs)
            else:
                result = cls(model, **kwargs)
            if speculative_decoding and result._use_cuda_graph:
                result._load_speculative_session(warmup=kwargs.get("warmups", 3) > 0)
        except BaseException:
            if prefill_model is not None:
                prefill_model.close()
            model.close()
            raise
        result.load_ms = elapsed
        return result


    def info(self):
        import torch
        self._require_open()
        artifact = Path(self.model.artifact)
        serving_source = hashlib.sha256()
        for source in sorted(Path(__file__).parent.glob("*.py")):
            serving_source.update(source.name.encode())
            serving_source.update(source.read_bytes())
        manifest = self.model.manifest
        graph_active = self.graph is not None
        if self._host_staged:
            decode = self._host_decode
            small_t_id = getattr(self.model, "_small_t_bucket_id", None)
            small_t = self.model.bucket_runtime(small_t_id) if small_t_id and "buckets" in manifest else None
            graph_active = bool(self._use_cuda_graph and (
                getattr(decode, "captured_graph_count", 0)
                or getattr(decode, "_cuda_graphs", None)
                or getattr(small_t, "captured_graph_count", 0)
            ))
            manifest = decode.manifest
        elif self._ragged is not None and "buckets" in manifest:
            graph_active = any(self.model.bucket_runtime(bucket).captured_graph_count
                               for bucket in self.model.bucket_ids)
            manifest = self._ragged.binding.manifest
        if self.prefill_model is not None:
            prefill_kind = "compiled_chunk_scan"
        else:
            prefill_kind = "chunked_prefill" if self.supports_incremental_prefill else "compiled_token_scan"
        library = getattr(self.model, "_library_handle", None)
        ns = device_namespace(torch, self.device)
        get_device_name = getattr(ns, "get_device_name", None) if ns is not None else None
        memory_allocated = getattr(ns, "memory_allocated", None) if ns is not None else None
        max_memory_allocated = getattr(ns, "max_memory_allocated", None) if ns is not None else None
        return {
            "backend": "flagmega",
            "prefill": prefill_kind,
            "prefill_chunk_tokens": getattr(self, "prefill_chunk", None),
            "vllm": False,
            "execution_policy": getattr(library, "execution_policy", None),
            "artifact_worker_count": getattr(library, "worker_count", None),
            "runtime_worker_count": getattr(library, "selected_worker_count", None),
            "device": str(self.device),
            "gpu": get_device_name(self.device) if callable(get_device_name) else None,
            "cuda_graph": graph_active,
            "capacity": self.capacity,
            "num_layers": self.num_layers,
            "vocab_size": self.vocab_size,
            "load_ms": self.load_ms,
            "prepare_ms": self.prepare_ms,
            "first_step_ms": getattr(self, "first_step_ms", None),
            "warmup_ms": getattr(self, "warmup_ms", None),
            "allocated_bytes": memory_allocated(self.device) if callable(memory_allocated) else None,
            "peak_allocated_bytes": max_memory_allocated(self.device) if callable(max_memory_allocated) else None,
            # The generated source's filename depends on the codegen
            # backend (`generated_kernels.py` for Triton, `.cpp` for the
            # C++/FTT backend), so take it from the manifest's own codegen
            # descriptor rather than assuming one.
            "artifact_source_sha256": (
                hashlib.sha256((artifact / str(manifest["codegen"]["source"])).read_bytes()).hexdigest()
                if manifest.get("codegen", {}).get("source")
                and (artifact / str(manifest["codegen"]["source"])).is_file()
                else str(
                    manifest.get("codegen", {}).get("source_sha256")
                    or manifest.get("codegen", {}).get("launch_contract_sha256")
                    or manifest.get("codegen", {}).get("library_sha256")
                    or manifest.get("artifact_semantic_hash")
                    or ""
                )
            ),
            "artifact_semantic_hash": manifest["semantic_hash"],
            "serving_source_sha256": serving_source.hexdigest(),
            "numerical_contract": self.model.ir_module.metadata.get("numerical_contract"),
            "resource": self.model.resource_report,
            "torch": torch.__version__,
        }

    def _require_open(self):
        if self.closed:
            raise ValueError("Generation backend is closed")

    def close(self):
        if not self.closed:
            self.synchronize()
            self.speculative_session = None
            self.graph = None
            if self.prefill_model is not None:
                self.prefill_model.close()
            self.prefill_model = None
            self.model.close()
            self.state = self.input_ids = self.logits = self.token = self._cpu_token = None
            self._ragged = self._sampled_token = None
            self.generator = None
            self.closed = True

def _worker_team_artifact(artifact):
    manifest = json.loads((Path(artifact) / "artifact.json").read_text("utf-8"))
    return manifest.get("codegen", {}).get("cpu_execution", {}).get("execution_policy") == "cpu-worker/v1"
