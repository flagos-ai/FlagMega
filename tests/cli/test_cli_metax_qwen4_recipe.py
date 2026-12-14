# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CLI contract tests for direct C550 GGUF compilation without GPU or weights."""

import pytest

from flagmega import cli
from flagmega.errors import IRSchemaError


@pytest.mark.parametrize('options,match', [
    (['--qwen4-draft-steps', '2', '--num-tokens', '3'], 'omit --num-tokens'),
    (['--qwen4-draft-steps', '2', '--revision', 'unknown'], 'compact-decode revision'),
    (['--qwen4-draft-steps', '2'], 'requires --target metax-c550'),
])
def test_qwen4_cli_rejects_incompatible_arguments_before_opening_weights(options, match):
    args = cli._parser().parse_args(['compile', '--model', 'missing.gguf', '--output', 'out', *options])
    with pytest.raises(IRSchemaError, match=match):
        cli._run(args)


@pytest.mark.parametrize('flag', ['--metax-r001-capped', '--no-qwen4-iq4-dual-b128'])
def test_retired_switches_are_not_accepted(flag):
    with pytest.raises(SystemExit):
        cli._parser().parse_args(['compile', '--model', 'model.gguf', '--output', 'out', flag])
