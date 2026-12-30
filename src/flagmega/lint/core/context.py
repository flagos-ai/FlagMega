# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lazy shared execution context passed to every registered lint rule."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from flagmega.lint.core.ledger import (
    DebtLedger,
    load_debt_ledger,
    measure_sizes,
    size_exemptions,
)
from flagmega.lint.core.sources import (
    FTT_DIRECTORY,
    SOURCE_DIRECTORY,
    Finding,
    PythonSource,
    collect_source_paths,
    is_colocated_test,
    source_cache,
)

_SAFETY_RULE = "static/safety"


@dataclass
class LintContext:
    """Lazy per-run context providing parsed Python sources, file paths, and debt ledger."""

    repo_root: Path
    selected_rules: tuple[str, ...]
    changed: set[Path]
    ledger_rule_ids: tuple[str, ...] = ()
    _sources: dict[str, PythonSource] | None = field(default=None, init=False, repr=False)
    _source_failures: list[Finding] = field(default_factory=list, init=False, repr=False)
    _paths: tuple[Path, ...] | None = field(default=None, init=False, repr=False)
    _ftt_paths: tuple[Path, ...] | None = field(default=None, init=False, repr=False)
    _ledger: DebtLedger | None = field(default=None, init=False, repr=False)
    _size_measures: dict[str, tuple[int, int]] | None = field(default=None, init=False, repr=False)
    _size_exemptions: dict[str, set[str]] | None = field(default=None, init=False, repr=False)

    @property
    def source_root(self) -> Path:
        return self.repo_root / SOURCE_DIRECTORY

    @property
    def ftt_root(self) -> Path:
        return self.repo_root / FTT_DIRECTORY

    @property
    def sources(self) -> dict[str, PythonSource]:
        if self._sources is None:
            loaded: dict[str, PythonSource] = {}
            failures: list[Finding] = []
            cache = source_cache(self.repo_root)
            for file in sorted(self.source_root.rglob("*.py")):
                if is_colocated_test(file.relative_to(self.source_root)):
                    continue
                try:
                    source = PythonSource.read(file, self.source_root, cache)
                except (OSError, UnicodeError, SyntaxError, ImportError) as error:
                    path = SOURCE_DIRECTORY / file.relative_to(self.source_root)
                    failures.append(
                        Finding(_SAFETY_RULE, path.as_posix(), getattr(error, "lineno", None) or 1, str(error)),
                    )
                else:
                    loaded[source.module] = source
            cache.save()
            self._sources = loaded
            self._source_failures = failures
        return self._sources

    @property
    def source_failures(self) -> tuple[Finding, ...]:
        return tuple(self._source_failures)

    @property
    def paths(self) -> tuple[Path, ...]:
        if self._paths is None:
            self._paths = collect_source_paths(self.source_root)
        return self._paths

    @property
    def ftt_paths(self) -> tuple[Path, ...]:
        if self._ftt_paths is None:
            self._ftt_paths = collect_source_paths(self.ftt_root) if self.ftt_root.is_dir() else ()
        return self._ftt_paths

    @property
    def ledger(self) -> DebtLedger:
        if self._ledger is None:
            self._ledger = load_debt_ledger(self.repo_root, self.ledger_rule_ids)
        return self._ledger

    @property
    def size_measures(self) -> dict[str, tuple[int, int]]:
        if self._size_measures is None:
            self._size_measures = measure_sizes(self.repo_root, self.paths, self.ftt_paths)
        return self._size_measures

    @property
    def size_exemptions(self) -> dict[str, set[str]]:
        if self._size_exemptions is None:
            self._size_exemptions = size_exemptions(self.repo_root, self.size_measures, self.ledger)
        return self._size_exemptions


__all__ = ["LintContext"]
