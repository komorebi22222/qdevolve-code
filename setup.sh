#!/usr/bin/env bash
set -euo pipefail
QDE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QDE_TARGET="${1:-all}"
QDE_ENV_PREFIX="${QDEVOLVE_ENV_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/qdevolve/envs}"
QDE_CONDA="${CONDA_EXE:-conda}"
case "$QDE_TARGET" in vmas|mctf|all) ;; *) echo 'Usage: bash setup.sh [vmas|mctf|all]' >&2; exit 2 ;; esac
if ! command -v "$QDE_CONDA" >/dev/null 2>&1; then
    echo 'Conda is required for setup.sh; alternatively pass an existing --python to run.py.' >&2
    exit 1
fi
install_group() {
    local group="$1" python_version="$2" torch_version="$3"
    local prefix="$QDE_ENV_PREFIX/$group"
    if [[ ! -x "$prefix/bin/python" ]]; then
        "$QDE_CONDA" create --prefix "$prefix" "python=$python_version" pip -y
    fi
    "$prefix/bin/python" -m pip install --upgrade pip setuptools wheel setuptools_scm
    "$prefix/bin/python" -m pip install "torch==$torch_version" --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
    "$prefix/bin/python" -m pip install -r "$QDE_ROOT/requirements/$group.txt"
    if [[ "$group" == mctf ]]; then
        local build_copy
        build_copy="$(mktemp -d "${TMPDIR:-/tmp}/qdevolve-pyquaticus-XXXXXX")"
        cp -a "$QDE_ROOT/experiments/mctf/pyquaticus" "$build_copy/pyquaticus"
        if ! SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYQUATICUS=0.0.0 \
          "$prefix/bin/python" -m pip install "$build_copy/pyquaticus" --no-deps; then
            rm -rf "$build_copy"
            return 1
        fi
        rm -rf "$build_copy"
    fi
    if [[ "${QDEVOLVE_INSTALL_UPSTREAM:-1}" == 1 ]]; then
        "$prefix/bin/python" -m pip install -r "$QDE_ROOT/requirements/upstream.txt"
    fi
}
if [[ "$QDE_TARGET" == vmas || "$QDE_TARGET" == all ]]; then install_group vmas 3.11 2.10.0; fi
if [[ "$QDE_TARGET" == mctf || "$QDE_TARGET" == all ]]; then install_group mctf 3.10 2.6.0; fi
echo "Environments installed outside the source folder: $QDE_ENV_PREFIX"
echo 'Run: bash run.sh check --suite cooperation (or pursuit_escape/mctf).'
