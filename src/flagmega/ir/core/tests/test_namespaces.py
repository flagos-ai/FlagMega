# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


def test_public_namespaces_import():
    import flagmega
    import flagmega.compiler.core.diagnostics
    import flagmega.compiler.core.rewrite.egraph
    import flagmega.compiler.core.evaluator
    import flagmega.compiler.core.importer
    import flagmega.ir
    import flagmega.compiler.core.passes
    import flagmega.compiler.core.rewrite.pattern_match
    import flagmega.compiler.core.rewrite
    import flagmega.runtime
    import flagmega.compiler.targets

    assert flagmega.__version__.startswith("0.1")
    assert flagmega.load is flagmega.runtime.load
    assert flagmega.DumpFlags.PassIR is flagmega.DumpFlags.PASS_IR
