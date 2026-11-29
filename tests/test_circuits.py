import json

import pytest

from opensemantics.explain import circuits


def _node(node_id, feature_type, layer, ctx, influence, **extra):
    return {
        "node_id": node_id,
        "feature_type": feature_type,
        "layer": layer,
        "ctx_idx": ctx,
        "influence": influence,
        "activation": extra.pop("activation", None),
        "clerp": extra.pop("clerp", ""),
        "token_prob": extra.pop("token_prob", 0.0),
        "is_target_logit": extra.pop("is_target_logit", False),
    }


@pytest.fixture
def graph_dir(tmp_path, monkeypatch):
    graph = {
        "metadata": {"slug": "tiny", "prompt": "<bos>Hi", "prompt_tokens": ["<bos>", "Hi"]},
        "nodes": [
            _node("E_2_0", "embedding", "E", 0, 0.1),
            _node("E_9_1", "embedding", "E", 1, 0.1),
            _node("3_17_1", "cross layer transcoder", "3", 1, 0.3, activation=5.0),
            _node("5_42_1", "cross layer transcoder", "5", 1, 0.5, activation=2.0),
            _node("4_-1_1", "mlp reconstruction error", "4", 1, 0.4),
            _node(
                "27_7_1", "logit", "27", 1, None,
                clerp='Output " there" (p=0.600)', token_prob=0.6, is_target_logit=True,
            ),
        ],
        "links": [
            {"source": "E_9_1", "target": "3_17_1", "weight": 2.0},
            {"source": "3_17_1", "target": "27_7_1", "weight": 1.5},
            {"source": "4_-1_1", "target": "27_7_1", "weight": -0.5},
            {"source": "5_42_1", "target": "27_7_1", "weight": 0.1},
        ],
    }
    (tmp_path / "tiny.json").write_text(json.dumps(graph))
    monkeypatch.setattr(circuits, "GRAPH_DIR", tmp_path)
    return tmp_path


def test_list_graphs_without_index(graph_dir):
    assert circuits.list_graphs() == [{"slug": "tiny", "prompt": None}]


def test_labels_and_kinds(graph_dir):
    nodes = {n["id"]: n for n in circuits.load_graph("tiny")["nodes"]}
    assert nodes["3_17_1"]["label"] == "L3/17"
    assert nodes["4_-1_1"]["kind"] == "error"
    assert nodes["E_9_1"]["label"] == "Hi"
    assert nodes["27_7_1"]["label"] == " there"
    assert nodes["27_7_1"]["prob"] == 0.6


def test_keeps_most_influential_nodes(graph_dir):
    graph = circuits.load_graph("tiny", max_nodes=1)
    ids = {n["id"] for n in graph["nodes"]}
    # Lowest cumulative influence wins; token and logit nodes are always kept.
    assert ids == {"E_2_0", "E_9_1", "3_17_1", "27_7_1"}
    assert all(l["source"] in ids and l["target"] in ids for l in graph["links"])


def test_exclude_errors_and_link_cap(graph_dir):
    graph = circuits.load_graph("tiny", max_links=1, include_errors=False)
    assert graph["links"] == [{"source": "E_9_1", "target": "3_17_1", "weight": 2.0}]
    assert all(n["kind"] != "error" for n in graph["nodes"])


@pytest.mark.parametrize("slug", ["missing", "../tiny", "a/b"])
def test_unknown_slug(graph_dir, slug):
    with pytest.raises(FileNotFoundError):
        circuits.load_graph(slug)
