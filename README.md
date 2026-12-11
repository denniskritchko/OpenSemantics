# OpenSemantics
Visualizing how a language model processes puns.

The web app takes a joke, runs Anthropic's open-source
[circuit-tracer](https://github.com/safety-research/circuit-tracer) on Gemma-2-2B, and draws the
resulting attribution graph as an interactive network: which internal features, at which words, push
the model toward the punchline. Edit a word or two and trace again to compare the two circuits side
by side. An optional **Explain this joke** button asks Claude for a short plain-language explanation
of the pun and of what the graph suggests.

## CMPT419 - For Prof / TA
There are two ways to look at the project:

| | **A. Quick look** | **B. Full setup** |
|---|---|---|
| What you can do | Explore a ready-made graph of one pun in the full viewer | Trace your own jokes, compare edits, and get Claude explanations |
| What you install | Python and Node packages only | Also circuit-tracer and the Gemma-2-2B model |
| Accounts and keys | None | Free Hugging Face account; Claude API key for explanations (optional) |
| Time and space | About 5 minutes, under 1 GB | 30–90 minutes the first time, about 20 GB disk, 16 GB+ RAM |

Both need **Python 3.11+**, **Node.js 18+** (with npm) and **git**, on macOS or Linux. On Windows, see
[Windows notes](#windows-notes).

### A. Quick look (no circuit-tracer)
The repo includes one example graph, for *"Why did the scarecrow win an award? Because he was
outstanding in his"* → **field**, and the app opens on it.

1. Download and install:

       git clone https://github.com/denniskritchko/OpenSemantics.git
       cd OpenSemantics
       python3 -m venv .venv
       source .venv/bin/activate
       pip install -e .
       cd web && npm ci && cd ..

2. Start the API and the web app, in two terminals from the `OpenSemantics` folder:

       # terminal 1: the API
       source .venv/bin/activate
       uvicorn opensemantics.api.app:app

       # terminal 2: the web app
       cd web
       npm run dev

3. Open <http://localhost:5173>.

Things to try: click a node to see its details in the side panel, move the **Nodes** slider, switch
between **Network** and **Layers**, and toggle **Error nodes**. See [Using the app](#using-the-app)
for how to read the graph.

Two things are switched off in this mode, and that's expected:
- **Tracing:** the pill under the joke box says *circuit-tracer: not running*, because tracing new
  jokes needs option B.
- **Explain this joke:** greyed out for the example, with a note saying why. It works on jokes you
  trace with option B and a Claude API key.

**About the example data:** it is modified to fit in the GitHub repo, and the app says so under the
graph. The full circuit-tracer graph is about 60 MB (2,279 nodes and 620,858 links). The bundled
copy in `data/examples/graphs/` (5.4 MB) keeps every node, but only the 74,197 links between the 600
most influential nodes. The viewer never reads more than that, so it draws exactly the same graph.

### B. Full setup (trace your own jokes)
This runs Gemma-2-2B and circuit-tracer on your machine. The first run downloads about 17 GB.

**1. Get access to Gemma-2-2B.** Log in at <https://huggingface.co>, accept the license at
<https://huggingface.co/google/gemma-2-2b> (usually granted right away), and create a **Read** token
at <https://huggingface.co/settings/tokens>.

**2. Download OpenSemantics and add your token:**

    git clone https://github.com/denniskritchko/OpenSemantics.git
    cd OpenSemantics
    cp .env.example .env

Edit `.env` so it reads `HF_TOKEN=hf_...` (no spaces around `=`). `.env` is gitignored. If you have
already run `hf auth login`, you can skip this.

**3. Install circuit-tracer** in its own environment, at the version this project was tested with:

    git clone https://github.com/safety-research/circuit-tracer.git ~/circuit-tracer
    cd ~/circuit-tracer
    git checkout 61bb62fea3e1af47cb1a723a12057199ab1e7063
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e .
    deactivate

If you put it somewhere other than `~/circuit-tracer`, set `CIRCUIT_TRACER_DIR` to that folder.

**4. Install the OpenSemantics API and web app** (from the `OpenSemantics` folder):

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"
    cd web && npm ci && cd ..

**5. Optional: set up Claude for Explain this joke.** It uses Anthropic's paid API, roughly a cent
per joke. With a [Claude Console](https://platform.claude.com) account (separate from a claude.ai
subscription), either run `ant auth login`, or create a key at
<https://platform.claude.com/settings/keys> and add `ANTHROPIC_API_KEY=sk-ant-...` to `.env`.

**6. Run it,** in three terminals from the `OpenSemantics` folder:

    # terminal 1: the tracer worker. The first start downloads the model (15–60 minutes);
    # later starts take 1–2 minutes. Wait for "ready on port 8042".
    scripts/tracer_worker.sh

    # terminal 2: the API
    source .venv/bin/activate
    uvicorn opensemantics.api.app:app --reload

    # terminal 3: the web app
    cd web
    npm run dev

Open <http://localhost:5173>. When the pill under the joke box says **circuit-tracer: ready**, type a
joke cut off before its punchline and press **Trace only** (about 2 minutes per new joke). Stop each
process with Ctrl+C; the worker frees about 10 GB of memory when stopped.

## Using the app
**Tracing**
- **Trace a joke:** type the joke cut off right before the punchline, for example `Why did the
  scarecrow win an award? Because he was outstanding in his`. Optionally add the punchline word
  (`field`), then press **Trace only**. A progress bar shows the current step and time left. Tracing
  the same prompt again is instant.
- **Punchline word:** with one, the graph explains only that word, even if the model finds it
  unlikely. Without one, it explains the model's own top guesses. It must be a single Gemma token; the
  app tells you if it isn't.
- **Compare:** with a graph shown, change a word or two and press **Trace & compare**. The original
  (A) and your edit (B) appear side by side with the changed words highlighted. The side panel shows
  the punchline's probability in each, the top guesses, features found in only one, and the biggest
  activation changes. Click a feature to outline the same feature in the other graph.

**Reading the graph**
- Grey squares are input words, blue circles are features (darker means a later layer), grey diamonds
  are unexplained "error" nodes, and aqua triangles are the model's output predictions.
- Grey edges excite the node they point to, and red edges inhibit it. Thicker edges are stronger.
- **Nodes** shows more or fewer of the most influential nodes. **Layers** switches to a
  layer-by-position layout. Drag to pan; Ctrl/⌘ + scroll or pinch to zoom.
- The URL records the graphs on screen (`?a=<slug>&b=<slug>`), so you can bookmark a comparison.

**Explain this joke**
- The box under the joke form holds the whole joke, punchline included. The button asks Claude
  (`claude-opus-5-5`) for the pun word, whether it's a sound-alike or a double meaning, and why it's
  funny.
- If the joke's graph is on screen, Claude also reads a compact summary of it and writes a short
  "What the network suggests" note. That note is a readable summary, not a measurement: it may
  contain mistakes, and the LLM's real reasoning could differ from it.
- Asking about the same joke again is free until the API restarts. Without Claude credentials the
  widget shows a message instead; everything else still works.

## How it works

    web app (React + D3)  ──>  API (FastAPI)  ──>  tracer worker (circuit-tracer + Gemma-2-2B)
    localhost:5173             localhost:8000      localhost:8042
                                     │                    │
                                     └── reads ── data/processed/graphs/ ── writes ──┘

- The **tracer worker** runs in circuit-tracer's own Python environment, because it brings PyTorch
  and the model. It keeps Gemma loaded, so each new joke only pays for the tracing.
- The **API** serves graphs to the web app, trims them to what the browser can draw, compares two
  graphs, and asks Claude for explanations.
- **Traced graphs** are saved in `data/processed/graphs/` (40–90 MB each) and are not committed to
  git. To share a set, copy that whole folder.
- The **bundled example** lives in `data/examples/graphs/` and is always listed first.
  `scripts/make_example_graph.py` rebuilds it from a full trace.

## Pun dataset and model scores
`data/labeled/semeval2017_last_word_puns.csv` holds the 200 puns the project studies: the first 200
puns in [SemEval-2017 Task 7](https://alt.qcri.org/semeval2017/task7/) whose pun word is the last
word. All 200 are heterographic (sound-alike) puns, because the dataset lists those first.

- `text` is the joke up to the pun word, `punchline` is the pun word, and `id` is the dataset's id.
- Rebuild it (or change the count with `--count`) with `python3 scripts/make_pun_csv.py`. This resets
  the CSV to those three columns, so re-run the scoring afterwards.

`scripts/score_puns.py` adds how strongly four models predict each punchline, with a plain forward
pass (no circuit-tracer): Gemma-2-2B (`gemma2`), Qwen3-1.7B (`qwen3`), Gemma-3-1B (`gemma3`) and
Llama-3.2-1B (`llama`). Each model gets six columns named `<model>_<version>_<value>`:

- **Version:** `plain` scores the text on its own. `pun` first shows three example puns, so the model
  knows it's reading puns. The exact prompt is in `data/labeled/pun_prompt.txt`.
- **Value:** `prob` is the probability of the whole punchline word, in percent. `rank` is its rank
  among the model's possible next tokens (1 = top guess). `top` is the word the model expected.

The script runs with circuit-tracer's Python, which has PyTorch, and takes about 10 minutes on an
M-series Mac. The first run downloads about 8.5 GB of models. Stop the tracer worker first if you
have 16 GB of RAM. Llama is gated like Gemma: accept Meta's license at
<https://huggingface.co/meta-llama/Llama-3.2-1B> (approval can take a few hours), or leave it out
with `--models`.

    ~/circuit-tracer/.venv/bin/python scripts/score_puns.py                          # all four
    ~/circuit-tracer/.venv/bin/python scripts/score_puns.py --models gemma2 qwen3    # just these

The jokes are from Miller, Hempelmann & Gurevych (2017), "SemEval-2017 Task 7: Detection and
Interpretation of English Puns", licensed CC BY 4.0 by the UKP Lab, TU Darmstadt.

## Configuration
| Setting | Default | What it does |
|---|---|---|
| `CIRCUIT_TRACER_DIR` | `~/circuit-tracer` | Where `scripts/*.sh` look for circuit-tracer |
| Worker `--device` | `cuda`, else `mps`, else `cpu` | Where the model runs |
| Worker `--max-feature-nodes` | `7500` | Fewer is faster but gives sparser graphs |
| Worker `--batch-size` | `256` | Lower it if you run out of memory |
| Worker `--port` | `8042` | If you change it, set `OPENSEMANTICS_TRACER_URL` to match |
| `OPENSEMANTICS_TRACER_URL` | `http://127.0.0.1:8042` | Where the API finds the worker |
| `OPENSEMANTICS_GRAPH_DIR` | `data/processed/graphs` | Where the API reads traced graphs |
| `OPENSEMANTICS_EXAMPLE_DIR` | `data/examples/graphs` | Bundled example graphs (a traced graph with the same name wins) |

Pass worker flags after the script, for example `scripts/tracer_worker.sh --device cpu`. The web app
expects the API on port 8000 (see `web/vite.config.ts`).

## Troubleshooting
**Starting the app**
- **"Couldn't reach the API":** start uvicorn from the `OpenSemantics` folder with its virtual
  environment active.
- **"Address already in use":** something else is using port 5173, 8000 or 8042. Stop it, or change
  the port (see [Configuration](#configuration)).

**Tracing**
- **The pill says "not running":** start the tracer worker (option B, step 6). It says "loading
  model…" until Gemma has loaded.
- **401 or "gated repo" in the worker log:** accept the Gemma license and check `HF_TOKEN` in `.env`.
- **"No circuit-tracer install found":** redo option B, step 3, or set `CIRCUIT_TRACER_DIR`.
- **Very slow, or the machine swaps:** close memory-heavy apps, or restart the worker with
  `--max-feature-nodes 4000` (faster, with fewer features per graph).
- **Out of memory:** restart the worker with `--batch-size 128`, or `--device cpu` (much slower).
- **"MPS backend may produce silently incorrect results" (Apple silicon):** a TransformerLens warning.
  Graphs are fine for exploring; re-trace key results with `--device cpu` before reporting them.
- **Your machine can't run the model:** build Gemma-2-2B graphs in the browser at
  <https://www.neuronpedia.org/gemma-2-2b/graph> instead.

**Explain this joke**
- **Greyed out:** expected for the bundled example. Trace a joke first (option B).
- **"No Claude API credentials":** add `ANTHROPIC_API_KEY` to `.env` or run `ant auth login` (option
  B, step 5).

### Windows notes
WSL2 is recommended: follow the Linux steps inside it. Natively in PowerShell (untested), activate
environments with `.venv\Scripts\Activate.ps1` instead of `source .venv/bin/activate`, copy the env
file with `copy .env.example .env`, and start the worker with circuit-tracer's Python:

    & "$HOME\circuit-tracer\.venv\Scripts\python.exe" scripts\tracer_worker.py

## Optional: circuit-tracer's own viewer
`scripts/trace.sh` runs circuit-tracer's command-line tool for one prompt and opens its original
viewer at <http://localhost:8041>, which is useful for comparison. Stop the tracer worker first,
unless you have memory for a second copy of the model. (macOS/Linux.)

    scripts/trace.sh "The capital of the state containing Dallas is" dallas

Its graphs go to `~/circuit-tracer/graph_files/`. Copy the `.json` files into
`data/processed/graphs/` to view them in OpenSemantics too.

## Development

    source .venv/bin/activate
    pytest                          # API and graph tests (no model needed)
    ruff check src tests scripts    # lint
    cd web && npm run build         # type-check and build the frontend

The optional `xai` extra (`pip install -e ".[dev,xai]"`) adds Captum, SHAP and BertViz for planned
attribution comparisons. The app doesn't need them, and they pull in several GB.

## Project layout
| Path | Purpose |
|---|---|
| `src/opensemantics/` | Python backend: the API (`api/`), graph loading and comparison (`explain/circuits.py`), the worker client (`explain/tracer.py`) and Claude explanations (`explain/humour.py`) |
| `scripts/` | The tracer worker (`tracer_worker.py`/`.sh`), circuit-tracer's CLI (`trace.sh`), the example-graph builder (`make_example_graph.py`), and the pun dataset scripts (`make_pun_csv.py`, `score_puns.py`) |
| `web/` | React + D3 frontend |
| `data/` | `examples/graphs/` the bundled example, `labeled/` the pun dataset, `processed/graphs/` traced graphs (gitignored), `raw/` downloads (gitignored) |
| `tests/` | pytest suite |
| `experiments/`, `notebooks/` | Evaluation runs and exploration |
| `paper/` | LaTeX write-up and figures |
| `references/` | `references.bib` and `NOTES.md` (why each paper matters) |
| `docs/` | Proposal and design notes |
