# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify 1-to-1 coverage between tests/features/ and the bilingual docs/features/ pages."""

from pathlib import Path
import re

REPO = Path(__file__).resolve().parents[2]
FEATURES_ROOT = REPO / "tests" / "features"
DOCS_FEATURES = REPO / "docs" / "features"

DOMAIN_DOCS = {
    "compiler_core": "compiler-core",
    "backends": "backends-and-packaging",
    "serving": "serving-and-batching",
    "execution": "execution-and-acceleration",
    "memory_offloading": "memory-and-offloading",
    "speculative": "speculative-and-sampling",
    "quantization": "quantization-and-formats",
    "distributed": "distributed",
}

TEST_REF_RE = re.compile(r"`(tests/features/[a-z0-9_]+/test_[a-z0-9_]+\.py)`")
ROW_ANCHOR_RE = re.compile(r"^\| \[\*\*[^*]+\*\*\]\(#([a-z0-9\-]+)\)")
EXPLICIT_ANCHOR_RE = re.compile(r"""<a\s[^>]*?id\s*=\s*["']([^"']+)["']""")


def _doc_test_refs(doc: Path) -> list[str]:
    return TEST_REF_RE.findall("\n".join(_matrix_rows(doc)))


def _matrix_rows(doc: Path) -> list[str]:
    lines = doc.read_text(encoding="utf-8").splitlines()
    in_matrix = False
    rows: list[str] = []
    for line in lines:
        if line.startswith("## Backend Support") or line.startswith("## 后端支持与泛化矩阵"):
            in_matrix = True
            continue
        if in_matrix and line.startswith(("## ", "### ", "---")):
            if rows:
                break
        if in_matrix and line.startswith("| ") and not line.startswith(("| Feature |", "| --- |")):
            rows.append(line)
    return rows


def test_feature_docs_and_tests_stay_in_bijection():
    on_disk_domains = sorted(p.name for p in FEATURES_ROOT.iterdir() if p.is_dir() and not p.name.startswith("__"))
    assert set(on_disk_domains) == set(DOMAIN_DOCS), "DOMAIN_DOCS must match tests/features/ subdirectories"

    all_en_refs: list[str] = []
    all_zh_refs: list[str] = []

    for domain, slug in DOMAIN_DOCS.items():
        en_doc = DOCS_FEATURES / f"{slug}.md"
        zh_doc = DOCS_FEATURES / f"{slug}.zh-CN.md"
        assert en_doc.is_file(), f"Missing English feature doc: {en_doc}"
        assert zh_doc.is_file(), f"Missing Chinese feature doc: {zh_doc}"

        en_refs = _doc_test_refs(en_doc)
        zh_refs = _doc_test_refs(zh_doc)
        assert len(en_refs) == len(set(en_refs)), f"Duplicate test path in {en_doc.name}"
        assert len(zh_refs) == len(set(zh_refs)), f"Duplicate test path in {zh_doc.name}"
        assert set(en_refs) == set(zh_refs), f"{en_doc.name} and {zh_doc.name} disagree on test paths"

        domain_on_disk = {
            path.relative_to(REPO).as_posix()
            for path in sorted((FEATURES_ROOT / domain).glob("test_*.py"))
        }
        assert set(en_refs) == domain_on_disk, (
            f"{en_doc.name} test refs mismatch tests/features/{domain}/: "
            f"missing={sorted(domain_on_disk - set(en_refs))}, extra={sorted(set(en_refs) - domain_on_disk)}"
        )
        all_en_refs.extend(en_refs)
        all_zh_refs.extend(zh_refs)

    assert len(all_en_refs) == len(set(all_en_refs))
    assert set(all_en_refs) == set(all_zh_refs)


def test_every_feature_row_links_to_local_section_anchor():
    total_en_rows = 0
    total_zh_rows = 0
    for slug in DOMAIN_DOCS.values():
        en_doc = DOCS_FEATURES / f"{slug}.md"
        zh_doc = DOCS_FEATURES / f"{slug}.zh-CN.md"
        en_rows = _matrix_rows(en_doc)
        zh_rows = _matrix_rows(zh_doc)
        assert len(en_rows) == len(zh_rows) > 0, f"{slug}: EN/ZH matrix row count mismatch"
        total_en_rows += len(en_rows)
        total_zh_rows += len(zh_rows)

        for doc, rows in ((en_doc, en_rows), (zh_doc, zh_rows)):
            anchors = set(EXPLICIT_ANCHOR_RE.findall(doc.read_text(encoding="utf-8")))
            for row in rows:
                match = ROW_ANCHOR_RE.match(row)
                assert match is not None, f"{doc.name}: matrix row missing local anchor link: {row[:80]}"
                assert match.group(1) in anchors, f"{doc.name}: anchor #{match.group(1)} not defined in file"

    assert total_en_rows == total_zh_rows == 45
