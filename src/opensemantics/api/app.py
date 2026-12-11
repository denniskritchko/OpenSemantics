"""FastAPI app: POST /analyze {joke} -> tokens, sentiment, network, agent walk.

Also serves circuit-tracer attribution graphs from data/processed/graphs/ under /api/graphs, and
builds new ones through the circuit-tracer worker (scripts/tracer_worker.py) via POST /api/trace.
POST /api/explain asks Claude for a brief plain-language explanation of a joke and its graph.
"""
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from opensemantics.explain import circuits, humour, tracer

app = FastAPI(title="OpenSemantics")


class TraceRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=400)
    # A punchline word to explain; without it the graph explains the model's own top guesses.
    target: str | None = Field(None, max_length=40)


class ExplainRequest(BaseModel):
    joke: str = Field(min_length=1, max_length=600)
    # The joke's attribution graph, if one is on screen; Claude then also describes the network.
    slug: str | None = Field(None, max_length=100)


@app.get("/api/graphs")
def list_graphs() -> list[dict]:
    return circuits.list_graphs()


@app.get("/api/graphs/{slug}")
def get_graph(
    slug: str,
    max_nodes: int = Query(80, ge=1, le=circuits.CORE_LIMIT),
    max_links: int = Query(300, ge=0, le=5000),
    include_errors: bool = True,
) -> dict:
    try:
        return circuits.load_graph(slug, max_nodes, max_links, include_errors)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"No graph named {slug!r}")


@app.get("/api/compare")
def compare_graphs(a: str, b: str) -> dict:
    try:
        return circuits.compare_graphs(a, b)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"No graph named {str(e)!r}")


@app.get("/api/tracer")
def tracer_status() -> dict:
    return tracer.status()


@app.post("/api/trace")
def trace(request: TraceRequest) -> dict:
    # Trailing whitespace changes tokenization, and the model predicts the word after the prompt.
    prompt = request.prompt.strip()
    target = (request.target or "").strip() or None
    if not prompt:
        raise HTTPException(status_code=422, detail="Enter a joke to trace.")
    if target and len(target.split()) > 1:
        raise HTTPException(status_code=422, detail="The punchline target must be a single word.")

    slug = circuits.trace_slug(prompt, target)
    if circuits.has_graph(slug):
        return {"slug": slug, "cached": True}
    try:
        result = tracer.trace(prompt, slug, target)
    except tracer.TracerError as e:
        raise HTTPException(status_code=e.status, detail=e.message)
    return {"slug": slug, "cached": False, "seconds": result.get("seconds")}


@app.post("/api/explain")
def explain_joke(request: ExplainRequest) -> dict:
    joke = request.joke.strip()
    if not joke:
        raise HTTPException(status_code=422, detail="Enter a joke to explain.")
    if request.slug and not circuits.has_graph(request.slug):
        raise HTTPException(status_code=404, detail=f"No graph named {request.slug!r}")
    try:
        return humour.explain(joke, request.slug)
    except humour.ExplainError as e:
        raise HTTPException(status_code=e.status, detail=e.message)
