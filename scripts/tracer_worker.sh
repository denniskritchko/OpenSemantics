#!/usr/bin/env bash
# Start the circuit-tracer worker the web app uses to trace jokes (see scripts/tracer_worker.py).
# Loads Gemma-2-2B + transcoders once (~10 GB RAM while running); stop it with Ctrl+C.
#
# Usage: scripts/tracer_worker.sh [extra worker flags, e.g. --device cpu]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TRACER_DIR="${CIRCUIT_TRACER_DIR:-$HOME/circuit-tracer}"

set -a
source "$REPO_DIR/.env"
set +a

exec "$TRACER_DIR/.venv/bin/python" "$REPO_DIR/scripts/tracer_worker.py" \
  --graph-dir "$REPO_DIR/data/processed/graphs" "$@"
