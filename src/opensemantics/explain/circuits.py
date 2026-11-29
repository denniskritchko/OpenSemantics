"""Load circuit-tracer attribution graphs and prune them to a size the web view can draw.

Graph JSON files come from circuit-tracer (https://github.com/safety-research/circuit-tracer),
generated with scripts/trace.sh and copied into data/processed/graphs/. A node's "influence" is
circuit-tracer's cumulative influence score, so LOWER means MORE important; its own viewer keeps
nodes with influence <= the pruning threshold (circuit_tracer/graph.py and
circuit_tracer/frontend/assets/attribution_graph/util-cg.js in that repo).
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

GRAPH_DIR = Path(
    os.environ.get(
        "OPENSEMANTICS_GRAPH_DIR",
        Path(__file__).resolve().parents[3] / "data" / "processed" / "graphs",
    )
)
INDEX_FILE = "graph-metadata.json"
# Most feature/error nodes ever sent to the browser; also the cap on the max_nodes parameter.
CORE_LIMIT = 600

_SLUG_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_LOGIT_RE = re.compile(r'^Output "(.*)" \(p=')
_KINDS = {
    "embedding": "token",
    "cross layer transcoder": "feature",
    "mlp reconstruction error": "error",
    "logit": "logit",
}


def list_graphs() -> list[dict]:
    """Slugs and prompts of every graph in GRAPH_DIR."""
    index = GRAPH_DIR / INDEX_FILE
    entries = json.loads(index.read_text())["graphs"] if index.exists() else []
    graphs = [
        {"slug": e["slug"], "prompt": e.get("prompt")}
        for e in entries
        if (GRAPH_DIR / f"{e['slug']}.json").exists()
    ]
    known = {g["slug"] for g in graphs}
    for path in sorted(GRAPH_DIR.glob("*.json")):
        if path.name != INDEX_FILE and path.stem not in known:
            graphs.append({"slug": path.stem, "prompt": None})
    return graphs


def load_graph(
    slug: str, max_nodes: int = 80, max_links: int = 300, include_errors: bool = True
) -> dict:
    """Return the graph pruned to its `max_nodes` most influential feature/error nodes.

    Token and logit nodes are always kept. Of the links between kept nodes, the `max_links`
    strongest (by |weight|) are returned, and feature/error nodes left without links are dropped.
    Raises FileNotFoundError for an unknown slug.
    """
    if not _SLUG_RE.match(slug):
        raise FileNotFoundError(slug)
    path = GRAPH_DIR / f"{slug}.json"
    if not path.exists():
        raise FileNotFoundError(slug)
    return _pruned(str(path), path.stat().st_mtime_ns, max_nodes, max_links, include_errors)


@lru_cache(maxsize=32)
def _pruned(path: str, mtime: int, max_nodes: int, max_links: int, include_errors: bool) -> dict:
    core = _core(path, mtime)
    fixed = [n for n in core["nodes"] if n["kind"] in ("token", "logit")]
    ranked = [
        n
        for n in core["nodes"]
        if n["kind"] == "feature" or (include_errors and n["kind"] == "error")
    ]
    kept = fixed + ranked[:max_nodes]

    ids = {n["id"] for n in kept}
    links = [l for l in core["links"] if l["source"] in ids and l["target"] in ids]
    links = sorted(links, key=lambda l: -abs(l["weight"]))[:max_links]

    linked = {l["source"] for l in links} | {l["target"] for l in links}
    kept = [n for n in kept if n["kind"] in ("token", "logit") or n["id"] in linked]
    return {**core["meta"], "nodes": kept, "links": links}


@lru_cache(maxsize=4)
def _core(path: str, mtime: int) -> dict:
    """Parse a graph file once, keeping every token/logit node and the CORE_LIMIT best others."""
    raw = json.loads(Path(path).read_text())
    tokens = raw["metadata"]["prompt_tokens"]
    nodes = [_node(n, tokens) for n in raw["nodes"]]

    fixed = [n for n in nodes if n["kind"] in ("token", "logit")]
    ranked = sorted(
        (n for n in nodes if n["kind"] in ("feature", "error")),
        key=lambda n: n["influence"],
    )[:CORE_LIMIT]
    nodes = fixed + ranked

    ids = {n["id"] for n in nodes}
    links = [
        {"source": l["source"], "target": l["target"], "weight": l["weight"]}
        for l in raw["links"]
        if l["source"] in ids and l["target"] in ids
    ]
    meta = {
        "slug": raw["metadata"]["slug"],
        "prompt": raw["metadata"]["prompt"],
        "prompt_tokens": tokens,
        "total_nodes": len(raw["nodes"]),
        "total_links": len(raw["links"]),
    }
    return {"meta": meta, "nodes": nodes, "links": links}


def _node(raw: dict, tokens: list[str]) -> dict:
    kind = _KINDS.get(raw["feature_type"], raw["feature_type"])
    ctx = raw["ctx_idx"]
    node = {
        "id": raw["node_id"],
        "kind": kind,
        "layer": None if kind == "token" else int(raw["layer"]),
        "ctx": ctx,
        "token": tokens[ctx] if ctx < len(tokens) else "",
        "influence": raw["influence"],
        "activation": raw["activation"],
    }
    if kind == "feature":
        # node_id is "{layer}_{feature index}_{position}"
        node["feature"] = int(raw["node_id"].split("_")[1])
        node["label"] = f"L{node['layer']}/{node['feature']}"
    elif kind == "error":
        node["label"] = f"Error L{node['layer']}"
    elif kind == "token":
        node["label"] = node["token"]
    else:
        match = _LOGIT_RE.match(raw["clerp"])
        node["label"] = match.group(1) if match else raw["clerp"]
        node["prob"] = raw["token_prob"]
        node["target"] = raw["is_target_logit"]
    return node
