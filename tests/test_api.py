import pytest
from fastapi.testclient import TestClient

from opensemantics.api.app import app
from opensemantics.explain import circuits, tracer


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(circuits, "GRAPH_DIR", tmp_path)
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
