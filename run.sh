#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec "${QDEVOLVE_LAUNCHER_PYTHON:-python3}" run.py "$@"
