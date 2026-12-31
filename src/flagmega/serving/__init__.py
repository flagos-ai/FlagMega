# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone artifact-backed text generation and Ollama-compatible serving."""

from flagmega.serving.core.metrics import GenerationMetrics
from flagmega.serving.core.sampling import SamplingConfig
from flagmega.serving.engine.block_manager import PagedKVBlockManager, RecurrentStateSlotManager
from flagmega.serving.engine.continuous import ContinuousBatchEngine
from flagmega.serving.engine.scheduler import ContinuousBatchScheduler
from flagmega.serving.engine.text_engine import GenerationResult, TextGenerationEngine
from flagmega.serving.lifecycle.manager import ModelManager, ServeConfig
from flagmega.serving.registry.hardware.catalog import HardwareProfile
from flagmega.serving.registry.hardware.detection import detect_hardware
from flagmega.serving.registry.hardware.resolve import resolve_hardware
from flagmega.serving.registry.hub.download import download_hub_artifact
from flagmega.serving.registry.hub.ref import ArtifactVariant, DownloadedArtifact, ParsedModelRef, parse_model_ref
from flagmega.serving.registry.store import InstalledModel, ModelStore
from flagmega.serving.transport.server import OllamaServer

__all__ = [
    "ArtifactVariant",
    "ContinuousBatchEngine",
    "ContinuousBatchScheduler",
    "DownloadedArtifact",
    "GenerationMetrics",
    "GenerationResult",
    "HardwareProfile",
    "InstalledModel",
    "ModelManager",
    "ModelStore",
    "OllamaServer",
    "PagedKVBlockManager",
    "ParsedModelRef",
    "RecurrentStateSlotManager",
    "SamplingConfig",
    "ServeConfig",
    "TextGenerationEngine",
    "detect_hardware",
    "download_hub_artifact",
    "parse_model_ref",
    "resolve_hardware",
]
