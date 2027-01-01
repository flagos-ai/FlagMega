# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o text importer registration."""

from flagmega.compiler.core.importer.core.registry import ModelImporterSpec
from flagmega.compiler.models.minicpm_o.importer import import_text


def register_importers(registry):
    registry.register(ModelImporterSpec(
        "minicpm_o",
        frozenset({"MiniCPMO"}),
        frozenset({"minicpmo"}),
        lambda source, layer, revision, **options: import_text(source, revision, layer=layer),
        lambda source, revision, **options: import_text(source, revision),
    ))
