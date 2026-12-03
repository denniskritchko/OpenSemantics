"""Load circuit-tracer attribution graphs and prune them to a size the web view can draw.

Graph JSON files come from circuit-tracer (https://github.com/safety-research/circuit-tracer),
generated with scripts/trace.sh or the web app's tracer worker (scripts/tracer_worker.py) into
data/processed/graphs/. A node's "influence" is circuit-tracer's cumulative influence score, so
LOWER means MORE important; its own viewer keeps nodes with influence <= the pruning threshold
(circuit_tracer/graph.py and circuit_tracer/frontend/assets/attribution_graph/util-cg.js in that repo).
"""
from __future__ import annotations

import hashlib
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


def trace_slug(prompt: str, target: str | None) -> str:
    """Stable slug for a traced prompt, so tracing the same input twice reuses the graph."""
    return "p-" + hashlib.sha1(f"{prompt}\0{target or ''}".encode()).hexdigest()[:12]


def has_graph(slug: str) -> bool:
    return bool(_SLUG_RE.match(slug)) and (GRAPH_DIR / f"{slug}.json").exists()


def list_graphs() -> list[dict]:
    """Slugs, prompts and punchline targets of every graph in GRAPH_DIR."""
    index = _index()
    graphs = [
        {"slug": slug, "prompt": e.get("prompt"), "target": e.get("target")}
        for slug, e in index.items()
        if has_graph(slug)
    ]
    for path in sorted(GRAPH_DIR.glob("*.json")):
        if path.name != INDEX_FILE and path.stem not in index:
            graphs.append({"slug": path.stem, "prompt": None, "target": None})
    return graphs


def load_graph(
    slug: str, max_nodes: int = 80, max_links: int = 300, include_errors: bool = True
) -> dict:
    """Return the graph pruned to its `max_nodes` most influential feature/error nodes.

    Token and logit nodes are always kept. Of the links between kept nodes, the `max_links`
    strongest (by |weight|) are returned, and feature/error nodes left without links are dropped.
    Raises FileNotFoundError for an unknown slug.
    """
    path = _path(slug)
    pruned = _pruned(str(path), path.stat().st_mtime_ns, max_nodes, max_links, include_errors)
    return {**pruned, **_extras(slug)}


def compare_graphs(slug_a: str, slug_b: str, limit: int = 10) -> dict:
    """What changed between two graphs: output probabilities and which features are active.

    Features are matched by (layer, feature index) regardless of prompt position. "Only in A"
    means the feature is not in B's graph file, i.e. it was pruned or inactive there.
    """
    core_a, core_b = _core_for(slug_a), _core_for(slug_b)
    fa, fb = core_a["features"], core_b["features"]

    def by_influence(f: dict) -> float:
        return f["influence"]

    shared = [{"key": k, "a": fa[k], "b": fb[k]} for k in fa.keys() & fb.keys()]
    shared.sort(key=lambda s: -abs(s["b"]["activation"] - s["a"]["activation"]))
    return {
        "a": _summary(slug_a, core_a),
        "b": _summary(slug_b, core_b),
        "predictions": _merge_predictions(_predictions(slug_a, core_a), _predictions(slug_b, core_b)),
        "only_a": sorted((f for k, f in fa.items() if k not in fb), key=by_influence)[:limit],
        "only_b": sorted((f for k, f in fb.items() if k not in fa), key=by_influence)[:limit],
        "changed": shared[:limit],
        "shared_count": len(shared),
    }


def _path(slug: str) -> Path:
    if not has_graph(slug):
        raise FileNotFoundError(slug)
    return GRAPH_DIR / f"{slug}.json"


def _core_for(slug: str) -> dict:
    path = _path(slug)
    return _core(str(path), path.stat().st_mtime_ns)


def _index() -> dict[str, dict]:
    index = GRAPH_DIR / INDEX_FILE
    if not index.exists():
        return {}
    return {e["slug"]: e for e in json.loads(index.read_text())["graphs"]}


def _extras(slug: str) -> dict:
    """Fields the tracer worker adds to circuit-tracer's index entry (absent for CLI graphs)."""
    entry = _index().get(slug, {})
    return {"target": entry.get("target"), "predictions": entry.get("predictions")}


def _summary(slug: str, core: dict) -> dict:
    target = _extras(slug)["target"]
    logits = {n["label"]: n["prob"] for n in core["nodes"] if n["kind"] == "logit"}
    return {
        "slug": slug,
        "prompt": core["meta"]["prompt"],
        "target": target,
        "target_prob": logits.get(target) if target else None,
    }


def _predictions(slug: str, core: dict) -> list[dict]:
    """The model's top next-token guesses: recorded by the worker, else the graph's output nodes."""
    recorded = _extras(slug)["predictions"]
    if recorded:
        return recorded
    logits = [n for n in core["nodes"] if n["kind"] == "logit"]
    return [{"token": n["label"], "prob": n["prob"]} for n in sorted(logits, key=lambda n: -n["prob"])]


def _merge_predictions(a: list[dict], b: list[dict]) -> list[dict]:
    rows = {p["token"]: {"token": p["token"], "prob_a": p["prob"], "prob_b": None} for p in a}
    for p in b:
        rows.setdefault(p["token"], {"token": p["token"], "prob_a": None, "prob_b": None})
        rows[p["token"]]["prob_b"] = p["prob"]
    return list(rows.values())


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


@lru_cache(maxsize=8)
def _core(path: str, mtime: int) -> dict:
    """Parse a graph file once, keeping every token/logit node and the CORE_LIMIT best others."""
    raw = json.loads(Path(path).read_text())
    tokens = raw["metadata"]["prompt_tokens"]
    nodes = [_node(n, tokens) for n in raw["nodes"]]

    # Each feature's most influential occurrence, over the whole file (used by compare_graphs).
    features: dict[str, dict] = {}
    for n in nodes:
        if n["kind"] == "feature" and (
            n["label"] not in features or n["influence"] < features[n["label"]]["influence"]
        ):
            features[n["label"]] = {
                "key": n["label"],
                "id": n["id"],
                "layer": n["layer"],
                "feature": n["feature"],
                "token": n["token"],
                "activation": n["activation"],
                "influence": n["influence"],
            }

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
    return {"meta": meta, "nodes": nodes, "links": links, "features": features}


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
