# OpenSemantics
visualizing tokens for humourous sentences and evaluating ambiguity using LLMs

## Layout
| Path | Purpose |
|---|---|
| `src/opensemantics/` | Python backend: tokenization, sentiment (VADER), semantic network, agent, XAI, API |
| `web/` | React + D3 frontend: token view and network walkthrough |
| `data/` | `raw/` jokes, `labeled/` small gold subset, `processed/` derived (raw/processed gitignored) |
| `experiments/`, `notebooks/` | Evaluation runs and exploration |
| `paper/` | LaTeX writeup and figures |
| `references/` | `references.bib` + `NOTES.md` (why each paper matters) |
| `docs/` | Proposal and design notes |

## Setup
    python -m venv .venv && source .venv/bin/activate
    pip install -e ".[xai,dev]"
    uvicorn opensemantics.api.app:app --reload
    cd web && npm install && npm run dev

## Circuit tracing (attribution graphs)
Runs Anthropic's open-source [circuit-tracer](https://github.com/safety-research/circuit-tracer)
(see [Anthropic's release post](https://www.anthropic.com/research/open-source-circuit-tracing)) on
Gemma-2-2B locally. It uses open weights, so it does **not** need an Anthropic API key.
Tested on an Apple M4, 17 GB RAM, macOS, Python 3.13: ~39 s per graph after downloads.

1. **Requirements:** Python >= 3.10, ~10 GB free disk (about 5 GB transcoders + Gemma weights), and
   roughly 16 GB RAM (or a CUDA GPU). The first run downloads for ~15 min on a slow connection.
2. **Hugging Face access** (Gemma-2-2B is gated):
   - Accept the license at <https://huggingface.co/google/gemma-2-2b> while logged in.
   - Create a read token at <https://huggingface.co/settings/tokens>.
   - Put it in the repo-root `.env` (gitignored) as `HF_TOKEN=hf_...`, no spaces around `=`.
3. **Install** (separate env, kept out of this repo's venv):

       git clone https://github.com/safety-research/circuit-tracer.git ~/circuit-tracer
       cd ~/circuit-tracer && python3 -m venv .venv && source .venv/bin/activate
       pip install -e .

4. **Run** (adjust the `.env` path to where you cloned this repo):

       cd ~/circuit-tracer && source .venv/bin/activate
       set -a && source /path/to/OpenSemantics/.env && set +a
       circuit-tracer attribute --prompt "The capital of the state containing Dallas is" \
         --transcoder_set gemma --slug dallas --graph_file_dir ./graph_files \
         --device mps --dtype bfloat16 --offload cpu --server

   - Use `--device cuda` on an NVIDIA GPU (drop `--offload cpu` if you have >= 16 GB VRAM).
   - Add `-o graph.pt` to also save the raw graph for loading in Python.
5. **View:** open <http://localhost:8041> once the log prints `Starting server on port 8041`.
   Stop with Ctrl+C. Graphs are saved in `./graph_files/` and can be re-served with
   `circuit-tracer start-server --graph_file_dir ./graph_files`.
6. **Your own prompts:** change `--prompt` and `--slug`. Pick prompts with a clear next-token
   answer; the graph explains one next-token prediction.

Troubleshooting: a 401/"gated repo" error means the license isn't accepted or `HF_TOKEN` isn't
loaded; out-of-memory means lower `--max_feature_nodes` (default 7500) or `--batch_size`.
No GPU or too little RAM: build graphs at <https://www.neuronpedia.org/gemma-2-2b/graph> instead.

### Tracing jokes from the web app
After steps 1-3, run three processes from the repo root:

    scripts/tracer_worker.sh                                   # loads Gemma once (~1-2 min, ~10 GB)
    source .venv/bin/activate && uvicorn opensemantics.api.app:app --reload
    cd web && npm run dev                                      # http://localhost:5173

Type a joke cut off right before the punchline, optionally name the punchline word, and press
**Trace only**. To see how wording changes the circuit, pick a graph, edit a word or two, and press
**Trace & compare**: the original and edited graphs appear side by side, with the change in the
punchline's probability, the model's top guesses, and the features unique to each version.

- A new prompt takes ~2 minutes on an M-series Mac (more if the machine is swapping); repeats are instant.
- With a punchline word, the graph explains only that token. circuit-tracer prunes each output's
  circuit in proportion to its probability, so an unlikely punchline traced alongside the model's top
  guesses would mostly be pruned away. The word must be a single token for Gemma.
- Graphs are saved in `data/processed/graphs/` (gitignored; 40-90 MB each). The URL keeps the
  graphs shown (`?a=<slug>&b=<slug>`), which is handy for demos.
- `scripts/trace.sh "prompt" slug` still runs the CLI on its own; copy its
  `~/circuit-tracer/graph_files/*.json` into `data/processed/graphs/` to view them in the app.
