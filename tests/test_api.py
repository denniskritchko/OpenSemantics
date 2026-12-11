import pytest
from fastapi.testclient import TestClient

from opensemantics.api.app import app
from opensemantics.explain import circuits, humour, tracer


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(circuits, "GRAPH_DIR", tmp_path)
    monkeypatch.setattr(circuits, "EXAMPLE_DIR", tmp_path / "no-examples")
    return TestClient(app)


def test_trace_calls_worker_with_cleaned_input(client, monkeypatch):
    calls = []
    monkeypatch.setattr(
        tracer, "trace", lambda prompt, slug, target: calls.append((prompt, slug, target)) or {"seconds": 1.0}
    )
    res = client.post("/api/trace", json={"prompt": "  She looked  ", "target": " surprised "})
    assert res.status_code == 200
    assert calls == [("She looked", circuits.trace_slug("She looked", "surprised"), "surprised")]
    assert res.json()["cached"] is False


def test_trace_reuses_existing_graph(client, tmp_path, monkeypatch):
    slug = circuits.trace_slug("She looked", None)
    (tmp_path / f"{slug}.json").write_text("{}")
    monkeypatch.setattr(tracer, "trace", lambda *a: pytest.fail("worker should not be called"))
    assert client.post("/api/trace", json={"prompt": "She looked"}).json() == {"slug": slug, "cached": True}


def test_trace_rejects_multi_word_target(client):
    res = client.post("/api/trace", json={"prompt": "She looked", "target": "very surprised"})
    assert res.status_code == 422


def test_trace_reports_missing_worker(client, monkeypatch):
    monkeypatch.setattr(tracer, "TRACER_URL", "http://127.0.0.1:9")  # nothing listens here
    res = client.post("/api/trace", json={"prompt": "She looked"})
    assert res.status_code == 503
    assert "tracer_worker.sh" in res.json()["detail"]
    assert client.get("/api/tracer").json()["running"] is False


def test_explain_returns_claudes_reply(client, monkeypatch):
    calls = []
    reply = {"pun_word": "field", "kind": "double meaning", "meanings": ["a", "b"],
             "explanation": "x", "network": "", "model": "m", "used_graph": None}
    monkeypatch.setattr(humour, "explain", lambda joke, slug: calls.append((joke, slug)) or reply)
    response = client.post("/api/explain", json={"joke": "  outstanding in his field "})
    assert response.status_code == 200
    assert response.json() == reply
    assert calls == [("outstanding in his field", None)]


def test_explain_rejects_blank_joke(client):
    assert client.post("/api/explain", json={"joke": "   "}).status_code == 422


def test_explain_rejects_unknown_graph(client):
    response = client.post("/api/explain", json={"joke": "a joke", "slug": "missing"})
    assert response.status_code == 404


def test_explain_reports_missing_credentials(client, monkeypatch, tmp_path):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))  # no `ant auth login` profile here
    monkeypatch.setattr(humour, "REPO_DIR", tmp_path)  # and no .env
    humour._explain.cache_clear()
    response = client.post("/api/explain", json={"joke": "a joke"})
    assert response.status_code == 503
    assert "ANTHROPIC_API_KEY" in response.json()["detail"]
