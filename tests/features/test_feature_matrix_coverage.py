# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify 1-to-1 coverage between tests/features/ and the bilingual feature matrix docs."""

from pathlib import Path
import re

REPO = Path(__file__).resolve().parents[2]
FEATURES_ROOT = REPO / "tests" / "features"
EN_DOC = REPO / "docs" / "reference" / "features.md"
ZH_DOC = REPO / "docs" / "reference" / "features.zh-CN.md"
TEST_REF_RE = re.compile(r"`(tests/features/[a-z0-9_]+/test_[a-z0-9_]+\.py)`")


def _doc_test_refs(doc: Path) -> list[str]:
    return TEST_REF_RE.findall(doc.read_text(encoding="utf-8"))


def test_feature_matrix_docs_and_tests_stay_in_bijection():
    en_refs = _doc_test_refs(EN_DOC)
    zh_refs = _doc_test_refs(ZH_DOC)

    assert len(en_refs) == len(set(en_refs)), "Duplicate test path in features.md"
    assert len(zh_refs) == len(set(zh_refs)), "Duplicate test path in features.zh-CN.md"
    assert set(en_refs) == set(zh_refs), "English and Chinese feature matrices disagree on test paths"

    missing = [ref for ref in en_refs if not (REPO / ref).is_file()]
    assert missing == [], f"Missing feature test files: {missing}"

    on_disk = {
        path.relative_to(REPO).as_posix()
        for path in sorted(FEATURES_ROOT.glob("*/test_*.py"))
    }
    untracked = sorted(on_disk - set(en_refs))
    assert untracked == [], f"Feature tests not recorded in docs/reference/features*.md: {untracked}"


def test_every_feature_row_links_to_design_doc_anchor():
    row_link_re = re.compile(r"^\| \[\*\*[^*]+\*\*\]\(\.\./[^)#]+#[^)]+\)")
    for doc in (EN_DOC, ZH_DOC):
        lines = doc.read_text(encoding="utf-8").splitlines()
        in_sec = False
        rows = []
        for line in lines:
            if line.startswith("## 1. "):
                in_sec = True
            elif line.startswith(("## Related Documentation", "## 相关文档")):
                in_sec = False
            elif in_sec and line.startswith("| ") and not line.startswith(("| Feature |", "| --- |")):
                rows.append(line)
        assert len(rows) == 46, f"{doc.name}: expected 46 feature rows, found {len(rows)}"
        unlinked = [row[:80] for row in rows if not row_link_re.match(row)]
        assert unlinked == [], f"{doc.name}: feature rows missing design doc anchor links: {unlinked}"
