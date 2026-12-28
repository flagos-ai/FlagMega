# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


def test_public_namespaces_import():
    import flagmega
    import flagmega.compiler.diagnostics
    import flagmega.compiler.egraph
    import flagmega.compiler.evaluator
    import flagmega.compiler.importer
    import flagmega.ir
    import flagmega.compiler.passes
    import flagmega.compiler.pattern_match
    import flagmega.compiler.rules
    import flagmega.runtime
    import flagmega.compiler.targets

    assert flagmega.__version__.startswith("0.1")
    assert flagmega.load is flagmega.runtime.load
    assert flagmega.DumpFlags.PassIR is flagmega.DumpFlags.PASS_IR
