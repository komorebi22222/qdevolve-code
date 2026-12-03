#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec "${QDEVOLVE_MCTF_PYTHON:-python}" -m suite.run "$@"
