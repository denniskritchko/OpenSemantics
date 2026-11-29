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

# HF_TOKEN can come from the repo's .env, the environment, or `hf auth login`.
if [ -f "$REPO_DIR/.env" ]; then
  set -a
  source "$REPO_DIR/.env"
  set +a
fi

cd "$TRACER_DIR"
source .venv/bin/activate
# The GPU if there is one: CUDA (NVIDIA), then MPS (Apple silicon); otherwise the CPU.
DEVICE="${DEVICE:-$(python -c 'import torch; print("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")')}"
exec circuit-tracer attribute --prompt "$PROMPT" \
  --transcoder_set gemma --slug "$SLUG" --graph_file_dir ./graph_files \
  --device "$DEVICE" --dtype bfloat16 --offload cpu --server "${@:3}"
