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


def _logit(node_id, token, prob):
    return _node(
        node_id, "logit", "27", 1, None,
        clerp=f'Output "{token}" (p={prob:.3f})', token_prob=prob, is_target_logit=True,
    )


def _write(directory, slug, nodes, links):
    graph = {
        "metadata": {"slug": slug, "prompt": "<bos>Hi", "prompt_tokens": ["<bos>", "Hi"]},
        "nodes": nodes,
        "links": links,
    }
    (directory / f"{slug}.json").write_text(json.dumps(graph))


@pytest.fixture
def graph_dir(tmp_path, monkeypatch):
    _write(
        tmp_path,
        "tiny",
        [
            _node("E_2_0", "embedding", "E", 0, 0.1),
            _node("E_9_1", "embedding", "E", 1, 0.1),
            _node("3_17_1", "cross layer transcoder", "3", 1, 0.3, activation=5.0),
            _node("5_42_1", "cross layer transcoder", "5", 1, 0.5, activation=2.0),
            _node("4_-1_1", "mlp reconstruction error", "4", 1, 0.4),
            _logit("27_7_1", " there", 0.6),
        ],
        [
            {"source": "E_9_1", "target": "3_17_1", "weight": 2.0},
            {"source": "3_17_1", "target": "27_7_1", "weight": 1.5},
            {"source": "4_-1_1", "target": "27_7_1", "weight": -0.5},
            {"source": "5_42_1", "target": "27_7_1", "weight": 0.1},
        ],
    )
    monkeypatch.setattr(circuits, "GRAPH_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def two_graphs(graph_dir):
    _write(
        graph_dir,
        "edited",
        [
            _node("E_9_1", "embedding", "E", 1, 0.1),
            _node("3_17_1", "cross layer transcoder", "3", 1, 0.3, activation=1.0),
            _node("6_99_1", "cross layer transcoder", "6", 1, 0.2, activation=4.0),
            _logit("27_8_1", " joke", 0.05),
        ],
        [{"source": "6_99_1", "target": "27_8_1", "weight": 1.0}],
    )
    index = {
        "graphs": [
            {"slug": "tiny", "prompt": "<bos>Hi"},
            {
                "slug": "edited",
                "prompt": "<bos>Hi",
                "target": " joke",
                "predictions": [{"token": " there", "prob": 0.5}, {"token": " you", "prob": 0.2}],
            },
        ]
    }
    (graph_dir / circuits.INDEX_FILE).write_text(json.dumps(index))
    return graph_dir


def test_list_graphs_without_index(graph_dir):
    assert circuits.list_graphs() == [{"slug": "tiny", "prompt": None, "target": None}]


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


def test_worker_extras_come_from_index(two_graphs):
    graph = circuits.load_graph("edited")
    assert graph["target"] == " joke"
    assert graph["predictions"][0] == {"token": " there", "prob": 0.5}
    assert circuits.load_graph("tiny")["target"] is None


def test_compare_graphs(two_graphs):
    diff = circuits.compare_graphs("tiny", "edited")
    assert [f["key"] for f in diff["only_a"]] == ["L5/42"]
    assert [f["key"] for f in diff["only_b"]] == ["L6/99"]
    assert diff["changed"][0]["key"] == "L3/17"
    assert (diff["changed"][0]["a"]["activation"], diff["changed"][0]["b"]["activation"]) == (5.0, 1.0)
    assert diff["b"]["target"] == " joke" and diff["b"]["target_prob"] == 0.05
    # A has no recorded predictions, so its output nodes stand in for them.
    assert diff["predictions"] == [
        {"token": " there", "prob_a": 0.6, "prob_b": 0.5},
        {"token": " you", "prob_a": None, "prob_b": 0.2},
    ]


def test_trace_slug_is_stable_and_target_sensitive():
    assert circuits.trace_slug("Hi", None) == circuits.trace_slug("Hi", None)
    assert circuits.trace_slug("Hi", None) != circuits.trace_slug("Hi", "there")
    assert circuits.has_graph(circuits.trace_slug("Hi", None)) is False
