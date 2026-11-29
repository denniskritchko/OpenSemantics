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

### Viewing graphs in OpenSemantics
`scripts/trace.sh "prompt" slug` wraps step 4. Copy the resulting `~/circuit-tracer/graph_files/*.json`
into `data/processed/graphs/` (gitignored; files are 40-60 MB), then start the API and web app from
**Setup** and open <http://localhost:5173>. The view shows the most influential nodes as an
interactive network (or a layer-by-position layout), with node details in the side panel.
