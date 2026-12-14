import pytest
from fastapi.testclient import TestClient

import api
from rti_router.dataset import build
from rti_router.models import HybridRouter


@pytest.fixture
def client(encoder, monkeypatch):
    train, _ = build()
    router = HybridRouter(encoder).fit([r["text"] for r in train], [r["label"] for r in train])
    svc = api.RouterService()
    svc._router = router
    svc.threshold = 0.0
    api.app.dependency_overrides[api.get_service] = lambda: svc
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_health_does_not_load_the_model():
    body = TestClient(api.app).get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is False


def test_authorities(client):
    body = client.get("/v1/authorities").json()
    assert len(body) == 20 and {"label", "authority", "description"} <= set(body[0])


def test_route_english(client):
    resp = client.post("/v1/route", json={"text": "I want to know the current status of my income tax refund."})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["language"] == "en" and len(body["alternatives"]) == 2
    assert resp.headers["x-request-id"]


def test_route_bengali_is_detected(client):
    body = client.post("/v1/route", json={"text": "আমার আধার কার্ডে নামের বানান ভুল আছে।", "top_k": 1}).json()
    assert body["language"] == "bn" and body["alternatives"] == []


def test_review_flag_follows_threshold(client):
    api.app.dependency_overrides[api.get_service]().threshold = 1.01
    assert client.post("/v1/route", json={"text": "my provident fund withdrawal"}).json()["needs_review"] is True


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   "}, {"text": "12345 ???"}, {"text": "ok", "top_k": 9}])
def test_invalid_input_is_422(client, payload):
    assert client.post("/v1/route", json=payload).status_code == 422


def test_limits(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_CHARS", 10)
    assert client.post("/v1/route", json={"text": "my income tax refund is late"}).status_code == 413
    monkeypatch.setattr(api, "MAX_BATCH", 2)
    assert client.post("/v1/route/batch", json={"texts": ["a b", "c d", "e f"]}).status_code == 413


def test_batch(client):
    resp = client.post("/v1/route/batch", json={"texts": ["my GST refund claim", "আমার পাসপোর্টের আবেদন"]})
    assert resp.status_code == 200 and [r["language"] for r in resp.json()] == ["en", "bn"]
    assert client.post("/v1/route/batch", json={"texts": ["fine text", "!!!"]}).status_code == 422


def test_missing_artifact_is_503(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "ARTIFACT", tmp_path / "missing.joblib")
    svc = api.RouterService()
    api.app.dependency_overrides[api.get_service] = lambda: svc
    try:
        assert TestClient(api.app).post("/v1/route", json={"text": "my GST refund"}).status_code == 503
    finally:
        api.app.dependency_overrides.clear()
