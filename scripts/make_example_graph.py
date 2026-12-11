"""Trim a traced attribution graph into a small example that can be committed to the repo.

The full circuit-tracer graph for the scarecrow joke is about 60 MB (2,279 nodes, 620,858 links),
too big to commit comfortably. The API never reads more than the token/logit nodes plus the
CORE_LIMIT (600) most influential feature/error nodes and the links between them
(opensemantics.explain.circuits._core), so this keeps every node but only those links. Everything
the app draws, compares or summarises is therefore the same as with the full file; only links the
app never uses are removed (and the file's link total shrinks accordingly).

Usage: python scripts/make_example_graph.py [source-slug] [example-slug]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_DIR / "data" / "processed" / "graphs"
OUT_DIR = REPO_DIR / "data" / "examples" / "graphs"
INDEX_FILE = "graph-metadata.json"

CORE_LIMIT = 600  # opensemantics.explain.circuits.CORE_LIMIT
NODE_FIELDS = ("node_id", "feature", "layer", "ctx_idx", "feature_type", "token_prob",
               "is_target_logit", "clerp", "influence", "activation")

NOTE = ("Example data, modified to fit in the GitHub repo: this graph is trimmed from the full "
        "circuit-tracer output ({links:,} links) to the {kept_links:,} links between its {core} most "
        "influential nodes, which is all the viewer reads. Every node is kept. Trace the joke "
        "yourself with circuit-tracer for the unmodified graph.")


def trim(raw: dict) -> tuple[list[dict], list[dict]]:
    """Every node (fewer fields), and only the links between the nodes the API ever loads."""
    nodes = raw["nodes"]
    fixed = {n["node_id"] for n in nodes if n["feature_type"] in ("embedding", "logit")}
    core = sorted(
        (n for n in nodes if n["feature_type"] in ("cross layer transcoder", "mlp reconstruction error")),
        key=lambda n: n["influence"],
    )[:CORE_LIMIT]
    ids = fixed | {n["node_id"] for n in core}
    links = [l for l in raw["links"] if l["source"] in ids and l["target"] in ids]
    return [{k: n[k] for k in NODE_FIELDS} for n in nodes], links


def main(source: str = "p-ea0870f64f8a", slug: str = "example-scarecrow") -> None:
    raw = json.loads((SRC_DIR / f"{source}.json").read_text())
    nodes, links = trim(raw)
    note = NOTE.format(links=len(raw["links"]), kept_links=len(links), core=CORE_LIMIT)
    metadata = {**raw["metadata"], "slug": slug, "note": note, "trimmed_from": {
        "slug": source, "nodes": len(raw["nodes"]), "links": len(raw["links"])}}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{slug}.json"
    out.write_text(json.dumps({"metadata": metadata, "nodes": nodes, "links": links}, separators=(",", ":")))

    # Index entry: the worker's target and top predictions for this joke, plus the disclaimer.
    entry = next(e for e in json.loads((SRC_DIR / INDEX_FILE).read_text())["graphs"] if e["slug"] == source)
    entry = {**entry, "slug": slug, "note": note}
    (OUT_DIR / INDEX_FILE).write_text(json.dumps({"graphs": [entry]}, indent=2) + "\n")
    print(f"{out.relative_to(REPO_DIR)}: {len(nodes)} nodes, {len(links)} links, "
          f"{out.stat().st_size / 1e6:.1f} MB (from {len(raw['nodes'])} nodes, {len(raw['links'])} links)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
