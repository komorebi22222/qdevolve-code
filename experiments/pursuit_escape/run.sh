#!/usr/bin/env bash
set -euo pipefail
DOMAIN_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${QDEVOLVE_VMAS_PYTHON:-python3}" "$DOMAIN_ROOT/run.py" "$@"
