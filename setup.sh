#!/usr/bin/env bash
# Thin wrapper around setup.py so `bash setup.sh` / `./setup.sh` works too.
# See `python setup.py --help` for options.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "python3 not found on PATH. Install Python 3.11+ and try again." >&2
    exit 1
fi

exec "$PYTHON_BIN" setup.py "$@"
