#!/usr/bin/env bash
# Build a circuit-tracer attribution graph for one prompt and serve it at http://localhost:8041.
# Source: https://github.com/safety-research/circuit-tracer (CLI usage); setup steps in README.md.
#
# Usage: scripts/trace.sh ["prompt"] [slug] [extra circuit-tracer flags...]
#   scripts/trace.sh
#   scripts/trace.sh "I told my wife she was drawing her eyebrows too high. She looked" eyebrows
#   scripts/trace.sh "..." eyebrows --device cpu
set -euo pipefail

PROMPT="${1:-The capital of the state containing Dallas is}"
SLUG="${2:-dallas}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TRACER_DIR="${CIRCUIT_TRACER_DIR:-$HOME/circuit-tracer}"

set -a
source "$REPO_DIR/.env"
set +a

cd "$TRACER_DIR"
source .venv/bin/activate
exec circuit-tracer attribute --prompt "$PROMPT" \
  --transcoder_set gemma --slug "$SLUG" --graph_file_dir ./graph_files \
  --device mps --dtype bfloat16 --offload cpu --server "${@:3}"
