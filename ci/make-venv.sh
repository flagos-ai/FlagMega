#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Create a venv that has a working pip, on whatever python3 the runner has.
#
# The self-hosted NVIDIA runner ships a python3 built without ensurepip *and*
# without the pip module, so neither `python3 -m venv` nor the usual
# `python3 -m pip --python <venv>` fallback can produce a pip. Three routes are
# tried in order of how much they trust the box:
#
#   1. plain `python3 -m venv`                       (python3 has ensurepip)
#   2. `--without-pip`, then seed from the runner's  (python3 has pip itself)
#      own pip
#   3. `--without-pip`, then bootstrap get-pip.py    (python3 has neither)
#
# Usage: ci/make-venv.sh <venv-dir> [extra venv args...]
# `extra venv args` are passed to every venv invocation, e.g.
# --system-site-packages.

set -euo pipefail

if (( $# < 1 )); then
    echo "usage: $0 <venv-dir> [venv args...]" >&2
    exit 2
fi

venv_dir="$1"
shift

# install_pip_if_missing <venv-dir>
# True when the venv can `import pip` afterwards.
install_pip_if_missing() {
    local dir="$1"
    if "$dir/bin/python" -c 'import pip' >/dev/null 2>&1; then
        return 0
    fi

    # 2. The runner's interpreter may carry pip even when the venv could not
    #    seed itself.
    if python3 -c 'import pip' >/dev/null 2>&1; then
        if python3 -m pip --python "$dir/bin/python" install --upgrade pip >/dev/null 2>&1; then
            "$dir/bin/python" -c 'import pip' >/dev/null 2>&1 && return 0
        fi
    fi

    # 3. Neither does. get-pip.py installs into the interpreter that runs it,
    #    so run it with the venv's python.
    local bootstrap
    bootstrap="$(mktemp -d)/get-pip.py"
    if curl -fsSL --retry 5 --retry-delay 5 --retry-all-errors -o "$bootstrap" \
        https://bootstrap.pypa.io/get-pip.py; then
        if "$dir/bin/python" "$bootstrap" --quiet --disable-pip-version-check; then
            "$dir/bin/python" -c 'import pip' >/dev/null 2>&1 && return 0
        fi
    fi

    return 1
}

echo "python3: $(python3 -c 'import sys; print(sys.version.split()[0], sys.executable)')"

# 1. Let venv seed pip itself.
if python3 -m venv --clear "$@" "$venv_dir" >/dev/null 2>&1; then
    if install_pip_if_missing "$venv_dir"; then
        echo "created $venv_dir (venv seeded its own pip)"
        exit 0
    fi
    echo "venv succeeded but left no usable pip; retrying without pip"
fi

# 2./3. Build a pip-less venv and bootstrap pip into it.
python3 -m venv --clear --without-pip "$@" "$venv_dir"
if install_pip_if_missing "$venv_dir"; then
    echo "created $venv_dir (pip bootstrapped)"
    exit 0
fi

echo "::error::could not give $venv_dir a working pip (no ensurepip, no pip module, get-pip.py failed)" >&2
exit 1
