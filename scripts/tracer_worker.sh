#!/usr/bin/env bash
# Start the circuit-tracer worker the web app uses to trace jokes (see scripts/tracer_worker.py),
# with circuit-tracer's own Python. Set CIRCUIT_TRACER_DIR if you cloned circuit-tracer somewhere
# other than ~/circuit-tracer. Loads Gemma-2-2B + transcoders once (~10 GB RAM); stop with Ctrl+C.
#
# Usage: scripts/tracer_worker.sh [worker flags, e.g. --device cpu]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TRACER_DIR="${CIRCUIT_TRACER_DIR:-$HOME/circuit-tracer}"
PYTHON="$TRACER_DIR/.venv/bin/python"

if [ ! -x "$PYTHON" ]; then
  echo "No circuit-tracer install found at $TRACER_DIR (expected $PYTHON)." >&2
  echo "Install it as described in README.md, or set CIRCUIT_TRACER_DIR to where you cloned it." >&2
  exit 1
fi

exec "$PYTHON" "$REPO_DIR/scripts/tracer_worker.py" "$@"
