# OpenSemantics
Visualizing how a language model processes humorous sentences, and evaluating ambiguity using LLMs.

The web app takes a joke, runs Anthropic's open-source
[circuit-tracer](https://github.com/safety-research/circuit-tracer) on Gemma-2-2B, and draws the
resulting attribution graph as an interactive network: which features, at which words, push the model
toward the punchline. Edit a word or two and trace again to see side by side how the circuit and the
punchline's probability change.

Everything runs locally on open weights. You need a free Hugging Face account, but **no** Anthropic
or other paid API key.

## How it fits together

    web app (React + D3)  ──>  API (FastAPI)  ──>  tracer worker (circuit-tracer + Gemma-2-2B)
    localhost:5173             localhost:8000      localhost:8042
                                     │                    │
                                     └── reads ── data/processed/graphs/ ── writes ──┘

The tracer worker runs in **circuit-tracer's own Python environment**, separate from this repo's,
because it brings PyTorch and the model with it. It keeps Gemma loaded between requests so each new
joke only pays for the tracing itself.

## Requirements
- **OS:** macOS on Apple silicon (tested) or Linux (should work; an NVIDIA GPU is used automatically).
  On Windows, use [WSL2](https://learn.microsoft.com/windows/wsl/install); native Windows is untested
  (see [Windows notes](#windows-notes)).
- **Python 3.11 or newer** (tested with 3.12 and 3.14), **Node.js 18 or newer** with npm, and git.
- **Memory:** the tracer worker holds about 10 GB while it runs. 16 GB of RAM is the minimum and 24 GB
  is comfortable.
- **Disk:** about 20 GB free. The model and transcoders take about 17 GB in the Hugging Face cache, and
  the two Python environments about 2 GB.
- **A Hugging Face account** (free), for access to the gated Gemma model.

## Setup (once per machine)

### 1. Get access to Gemma-2-2B on Hugging Face
1. Log in at <https://huggingface.co> and accept the license at <https://huggingface.co/google/gemma-2-2b>.
   Access is usually granted right away.
2. Create a token with **Read** access at <https://huggingface.co/settings/tokens>.

### 2. Clone OpenSemantics and add your token

    git clone https://github.com/denniskritchko/OpenSemantics.git
    cd OpenSemantics
    cp .env.example .env

Open `.env` and replace the placeholder so it reads `HF_TOKEN=hf_...` (no spaces around `=`).
`.env` is gitignored, so your token stays on your machine. If you've already run `hf auth login`, you
can skip this file.

### 3. Install circuit-tracer in its own environment
Clone it next to your home folder, at the version OpenSemantics was tested with:

    git clone https://github.com/safety-research/circuit-tracer.git ~/circuit-tracer
    cd ~/circuit-tracer
    git checkout 61bb62fea3e1af47cb1a723a12057199ab1e7063
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e .
    deactivate

If you clone it somewhere else, set `CIRCUIT_TRACER_DIR` to that folder when you start the worker
(step 1 under [Run the app](#run-the-app)). Newer circuit-tracer versions may work. If one changes
the internals the worker uses for progress, tracing still works but the progress bar falls back to
time estimates.

### 4. Install the OpenSemantics API
From the `OpenSemantics` folder:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"

Use `-e` (editable): the API finds `data/processed/graphs/` relative to the source folder. The
optional `xai` extra (`pip install -e ".[dev,xai]"`) adds Captum, SHAP and BertViz for planned
attribution comparisons. The app doesn't need them yet, and they pull in several GB.

### 5. Install the web app

    cd web
    npm ci
    cd ..

## Run the app
Use three terminals, all starting in the `OpenSemantics` folder.

1. **Tracer worker.** The first run downloads about 17 GB, which can take 15–60 minutes. After that,
   loading takes 1–2 minutes. Wait for `ready on port 8042` in the log.

       scripts/tracer_worker.sh

2. **API:**

       source .venv/bin/activate
       uvicorn opensemantics.api.app:app --reload

3. **Web app:**

       cd web
       npm run dev

Open <http://localhost:5173>. The pill under the joke box shows **circuit-tracer: ready** once the
worker has loaded. Stop each process with Ctrl+C. The worker frees its ~10 GB when stopped.

## Using the app
- **Trace a joke:** type the joke cut off right before the punchline (for example,
  `Why did the scarecrow win an award? Because he was outstanding in his`). Optionally type the
  punchline word (`field`), then press **Trace only**. A new prompt takes 1.5–2.5 minutes on an
  M-series Mac, and a progress bar shows the current step and the time left. Re-tracing the same
  prompt is instant.
- **Punchline word:** with one, the graph explains only that word, even if the model finds it
  unlikely. Without one, it explains the model's own top guesses. The word must be a single token
  for Gemma; the app tells you if it isn't. (circuit-tracer prunes each output's circuit in proportion
  to its probability, so an unlikely punchline traced alongside the model's top guesses would mostly be
  pruned away.)
- **Compare:** pick a graph, change a word or two in the joke box, and press **Trace & compare**. The
  original (A) and your edit (B) appear side by side with the changed words highlighted. The side
  panel shows the punchline's probability in each version, the model's top guesses, the features found
  in only one version, and the biggest activation changes. Click a feature to outline the same feature
  in the other graph.
- **Reading the graph:**
  - Gray squares are input words, blue circles are features (darker means a later layer), gray
    diamonds are unexplained "error" nodes, and aqua triangles are outputs.
  - Gray edges excite and red edges inhibit; thicker means stronger.
  - **Layers** switches to a layer-by-position layout. The **Nodes** slider shows more or fewer of the
    most influential nodes.
- **Links:** the URL records which graphs are shown (`?a=<slug>&b=<slug>`), so you can bookmark a
  comparison for a demo.

Graphs are saved in `data/processed/graphs/` (40–90 MB each) and are **not** committed to git. Each
person traces their own. To hand someone a ready-made set, share the whole `data/processed/graphs/`
folder; it replaces their existing graph list.

## Configuration
| Setting | Default | What it does |
|---|---|---|
| `CIRCUIT_TRACER_DIR` | `~/circuit-tracer` | Where `scripts/*.sh` look for circuit-tracer |
| Worker `--device` | `cuda`, else `mps`, else `cpu` | Where the model runs |
| Worker `--max-feature-nodes` | `7500` | Fewer is faster but gives sparser graphs |
| Worker `--batch-size` | `256` | Lower it if you run out of memory |
| Worker `--port` | `8042` | If you change it, set `OPENSEMANTICS_TRACER_URL` for the API to match |
| `OPENSEMANTICS_TRACER_URL` | `http://127.0.0.1:8042` | Where the API finds the worker |
| `OPENSEMANTICS_GRAPH_DIR` | `data/processed/graphs` | Where the API reads graphs |

Pass worker flags after the script, for example `scripts/tracer_worker.sh --device cpu`. The web app
expects the API on port 8000 (see `web/vite.config.ts`).

## Troubleshooting
- **The pill says "not running":** start the tracer worker (step 1 under [Run the app](#run-the-app)).
  It says "loading model…" until Gemma has loaded.
- **"Couldn't reach the API":** start uvicorn from the `OpenSemantics` folder with its venv active.
- **401 or "gated repo" in the worker log:** accept the Gemma license and check `HF_TOKEN` in `.env`.
  The worker warns at startup if it can't find a token.
- **"No circuit-tracer install found":** redo setup step 3, or set `CIRCUIT_TRACER_DIR`.
- **Tracing is very slow, or the machine swaps:** close memory-heavy apps. If it's still too slow,
  restart the worker with `--max-feature-nodes 4000` (faster, with fewer features in each graph).
- **Out of memory:** restart the worker with `--batch-size 128`, or `--device cpu` (much slower).
- **"Address already in use":** something else is using port 5173, 8000 or 8042. Stop it, or change
  the port as described under [Configuration](#configuration).
- **"MPS backend may produce silently incorrect results" (Apple silicon):** this is a TransformerLens
  warning. Graphs are fine for exploring, but re-trace key results with `--device cpu` before
  reporting them.
- **Your machine can't run the model:** you can build Gemma-2-2B graphs in the browser at
  <https://www.neuronpedia.org/gemma-2-2b/graph> instead.

### Windows notes
WSL2 is recommended; follow the Linux steps inside it. Natively in PowerShell (untested):
activate environments with `.venv\Scripts\Activate.ps1` instead of `source .venv/bin/activate`, copy
the env file with `copy .env.example .env`, and start the worker directly with circuit-tracer's Python:

    & "$HOME\circuit-tracer\.venv\Scripts\python.exe" scripts\tracer_worker.py

## Optional: circuit-tracer's own viewer
`scripts/trace.sh` runs the `circuit-tracer` command-line tool for one prompt and opens its original
viewer at <http://localhost:8041>. It's useful for comparing with our view. (macOS/Linux; it needs the
worker to be stopped, or enough memory for a second copy of the model.)

    scripts/trace.sh "The capital of the state containing Dallas is" dallas

Its graphs go to `~/circuit-tracer/graph_files/`. Copy the `.json` files into
`data/processed/graphs/` to view them in OpenSemantics too. Pick prompts with a clear next word: a
graph explains one next-token prediction.

## Pun dataset
`data/labeled/semeval2017_last_word_puns.csv` holds the 200 puns the project studies: the first 200
puns in [SemEval-2017 Task 7](https://alt.qcri.org/semeval2017/task7/) whose pun word is the last
word. Columns: `text` (the joke up to the pun word), `punchline` (the pun word) and `id` (the
dataset's id). All 200 are heterographic (sound-alike) puns, because the dataset lists those first.
To rebuild it, or change the count with `--count`:

    python3 scripts/make_pun_csv.py

Rebuilding resets the CSV to those three columns, so re-run the scoring below afterwards.

### Model scores
`scripts/score_puns.py` adds how strongly each model predicts each punchline, with a plain forward
pass (no circuit-tracer). The models are Gemma-2-2B (`gemma2`), Qwen3-1.7B (`qwen3`),
Gemma-3-1B (`gemma3`) and Llama-3.2-1B (`llama`). Each model gets six columns, named
`<model>_<version>_<value>`:

- `plain` versions score the text on its own. `pun` versions put three example puns first, which
  tells the model it's reading puns. The exact prompt is saved in `data/labeled/pun_prompt.txt`.
- `prob` is the probability of the whole punchline word, in percent. `rank` is its rank among the
  model's possible next tokens (1 = top guess), and `top` is the word the model expected instead.

It runs with circuit-tracer's Python, which has PyTorch. The first time, it downloads Qwen3-1.7B
(4 GB), Gemma-3-1B (2 GB) and Llama-3.2-1B (2.5 GB). It takes about 10 minutes on an M-series Mac.
Stop the tracer worker first if you have 16 GB of RAM. Llama is gated like Gemma: accept Meta's
license at <https://huggingface.co/meta-llama/Llama-3.2-1B> first (approval can take a few hours),
or leave it out with `--models`.

    ~/circuit-tracer/.venv/bin/python scripts/score_puns.py                          # all four
    ~/circuit-tracer/.venv/bin/python scripts/score_puns.py --models gemma2 qwen3    # just these

The jokes are from Miller, Hempelmann & Gurevych (2017), "SemEval-2017 Task 7: Detection and
Interpretation of English Puns", licensed CC BY 4.0 by the UKP Lab, TU Darmstadt.

## Development
    source .venv/bin/activate
    pytest                          # API and graph tests (no model needed)
    ruff check src tests scripts    # lint
    cd web && npm run build         # type-check and build the frontend

## Project layout
| Path | Purpose |
|---|---|
| `src/opensemantics/` | Python backend: API (`api/`), graph loading and comparison (`explain/circuits.py`), worker client (`explain/tracer.py`); tokenization, sentiment (VADER), semantic network and agent are planned |
| `scripts/` | `tracer_worker.py`/`.sh` (the tracer worker), `trace.sh` (circuit-tracer CLI wrapper) |
| `web/` | React + D3 frontend |
| `data/` | `raw/` jokes, `labeled/` small gold subset, `processed/` derived data including `graphs/` (raw/processed gitignored) |
| `tests/` | pytest suite |
| `experiments/`, `notebooks/` | Evaluation runs and exploration |
| `paper/` | LaTeX writeup and figures |
| `references/` | `references.bib` + `NOTES.md` (why each paper matters) |
| `docs/` | Proposal and design notes |
