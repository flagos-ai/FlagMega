# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton source profiles for sparse and paged attention."""

from flagmega.codegen.triton.synthesizer import TemplateRecipe

_BASE = "kernels/attention"


def template_recipes() -> dict[str, TemplateRecipe]:
    return {
        f"{_BASE}/dsa_indexer/decode.py.jinja": TemplateRecipe(
            "families/templates/dsa_indexer.py.jinja", {},
            header="dsa_indexer/decode", requires_calls=True,
        ),
        f"{_BASE}/dsa_paged_attention/decode.py.jinja": TemplateRecipe(
            "families/templates/dsa_paged_attention.py.jinja", {},
            header="dsa_paged_attention/decode", requires_calls=True,
        ),
        f"{_BASE}/dsa_paged_attention/platforms/iluvatar/bi_v150/prefill.py.jinja": TemplateRecipe(
            "families/templates/dsa_paged_attention.py.jinja", {},
            header="dsa_paged_attention/bi_v150_prefill platform=iluvatar architecture=bi_v150",
        ),
        f"{_BASE}/paged_attention_gated_combine/decode.py.jinja": TemplateRecipe(
            f"{_BASE}/paged_attention_combine/_function.py.jinja",
            {"attention_combine_family": "paged_attention_gated_combine"},
            header="paged_attention_gated_combine/decode", requires_calls=True,
        ),
    }
