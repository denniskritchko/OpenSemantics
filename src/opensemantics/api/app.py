"""FastAPI app: POST /analyze {joke} -> tokens, sentiment, network, agent walk.

Also serves circuit-tracer attribution graphs from data/processed/graphs/ under /api/graphs.
"""
from fastapi import FastAPI, HTTPException, Query

from opensemantics.explain import circuits

app = FastAPI(title="OpenSemantics")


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
