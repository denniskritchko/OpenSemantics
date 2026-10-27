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
