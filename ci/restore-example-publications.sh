#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# The ci/example-publications-flagmega-2.0 tag keeps the generated fixtures
# reachable. Pin its commit to match the checked-in manifests and SVGs.
revision=3bbc3f17ed17080ff0a68a17639fa1d7ef5381db
sm120=examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4
sm90=examples/04-qwen4-35b-a3b/nvidia-h800-iq4
if ! git cat-file -e "$revision^{commit}" 2>/dev/null; then
  git fetch --no-tags --depth=1 https://github.com/flagos-ai/FlagMega.git "$revision"
fi
git archive "$revision" "$sm120/artifacts" "$sm120/figures" "$sm90/artifacts" |
  tar -x --wildcards --skip-old-files '*/artifacts/*.py' '*/figures/*.json'
