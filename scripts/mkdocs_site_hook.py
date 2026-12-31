# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mount the live Code Atlas, portal pages, and example figures in MkDocs."""

import os
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

from mkdocs.plugins import event_priority
from mkdocs.structure.files import File, InclusionLevel
from mkdocs.structure.nav import Section

_CATALOG = "models/index.md"
_SCHEDULES = "vendors/schedules/index.md"
_CACHE: dict[tuple[Path, str], tuple[dict[str, str], dict[str, Path]]] = {}


def _is_example(uri):
    path = PurePosixPath(uri)
    return path.parent == PurePosixPath("models") and path.suffix == ".md" and uri != _CATALOG


def _is_target_schedule(uri):
    path = PurePosixPath(uri)
    return path.parent == PurePosixPath("vendors/schedules") and path.suffix == ".md" and uri != _SCHEDULES


def _render_virtual_site(root: Path, ref: str) -> tuple[dict[str, str], dict[str, Path]]:
    key = (root, ref)
    if key in _CACHE:
        return _CACHE[key]
    source = str(root / "src")
    if source not in sys.path:
        sys.path.insert(0, source)

    from flagmega.query import build_codebase_graph, render_atlas_pages, render_portal_pages, render_schedule_pages

    graph = build_codebase_graph(root)
    portal, assets = render_portal_pages(root, github_ref=ref, graph=graph)
    generated = {
        **render_atlas_pages(root, github_ref=ref, graph=graph),
        **portal,
        **render_schedule_pages(root, github_ref=ref),
    }
    _CACHE[key] = (generated, assets)
    return generated, assets


def _localize_generated_file(file: File, config, i18n) -> File:
    """Attach locale paths and cross-language alternates for mkdocs-static-i18n."""
    if i18n is None:
        return file
    current_lang = i18n.current_language
    default_lang = i18n.default_language
    base_dest = Path(file.dest_path)
    base_url = file._get_url(config.use_directory_urls)

    if current_lang != default_lang:
        file.dest_path = str(Path(current_lang) / base_dest)
        file.abs_dest_path = os.path.normpath(os.path.join(config.site_dir, file.dest_path))
        file.url = file._get_url(config.use_directory_urls)

    file.locale = default_lang
    file.localization = None
    file.locale_alternate_of = current_lang
    file.norm_src_uri = file.src_uri
    alternates = {}
    for lang in sorted(i18n.build_languages):
        if lang == current_lang:
            alternates[lang] = file
        else:
            alt_url = base_url if lang == default_lang else f"{lang}/{base_url}"
            alternates[lang] = SimpleNamespace(
                url=alt_url,
                page=SimpleNamespace(canonical_url=None, abs_url=None),
            )
    file.alternates = alternates
    return file


@event_priority(-110)
def on_files(files, config):
    root = Path(config.config_file_path).resolve().parent
    ref = os.environ.get("FLAGMEGA_DOCS_GITHUB_REF") or "main"
    generated, assets = _render_virtual_site(root, ref)
    i18n = config.plugins.get("i18n")

    for uri, markdown in generated.items():
        hidden = _is_example(uri) or _is_target_schedule(uri)
        inclusion = InclusionLevel.NOT_IN_NAV if hidden else InclusionLevel.UNDEFINED
        file = File.generated(config, uri, content=markdown, inclusion=inclusion)
        files.append(_localize_generated_file(file, config, i18n))
    for uri, path in assets.items():
        file = File.generated(config, uri, abs_src_path=str(path))
        files.append(_localize_generated_file(file, config, i18n))
    return files


def _mount_children(nav, files, index_uri: str, section_title: str, predicate):
    index_file = files.get_file_from_path(index_uri)
    if index_file is None or index_file.page is None:
        return
    catalog = index_file.page
    pages = [file.page for file in files if file.generated_by and predicate(file.src_uri)]
    if not pages:
        return
    parent = catalog.parent
    section = Section(section_title, pages)
    section.parent = parent
    parent.children.append(section)
    for page in pages:
        page.parent = section
    position = nav.pages.index(catalog) + 1
    nav.pages[position:position] = pages


def on_nav(nav, config, files):
    _mount_children(nav, files, _CATALOG, "All Examples", _is_example)
    _mount_children(nav, files, _SCHEDULES, "Target Schedules", _is_target_schedule)
    for previous, following in zip(nav.pages, nav.pages[1:], strict=False):
        previous.next_page = following
        following.previous_page = previous
    return nav
