from dataclasses import replace
from email.message import EmailMessage

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app


TEST_SECRET = "synthetic-test-secret-" * 2
AUTH = {"Authorization": f"Bearer {TEST_SECRET}"}


def test_demo_requires_secret(settings):
    with pytest.raises(ValueError, match="SPAM_API_SECRET"):
        replace(settings, demo_mode=True, api_secret="")


def test_render_always_uses_demo_mode(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("SPAM_DEMO_MODE", "false")
    monkeypatch.delenv("SPAM_API_SECRET", raising=False)
    with pytest.raises(ValueError, match="SPAM_API_SECRET"):
        Settings()

def test_demo_prediction_paths_and_no_storage(settings):
    demo = replace(settings, demo_mode=True, api_secret=TEST_SECRET)
    with TestClient(create_app(demo)) as client:
        assert client.get("/health").json() == {"status": "ready"}
        assert client.get("/model-info").json()["demo_mode"] is True
        for route in ("/predict", "/predict/batch", "/predict/eml"):
            assert client.post(route, content=b"x" * 2_000_000).status_code == 401
        assert client.post("/predict", json={"body": "hello"}, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.post("/predict", json={"body": "hello"}, headers=AUTH).status_code == 200
        assert client.post("/predict/batch", json={"emails": [{"body": "synthetic"}]}, headers=AUTH).status_code == 200
        assert client.post("/predict", json={"body": "x" * 200}, headers=AUTH).status_code == 413
        message = EmailMessage()
        message["Subject"] = "Synthetic example"
        message.set_content("Example body")
        response = client.post("/predict/eml", headers=AUTH, files={"file": ("test.eml", message.as_bytes())})
        assert response.status_code == 200
        assert response.json()["body"].strip() == "Example body"
        assert client.post("/predict/", json={"body": "hello"}).status_code == 404
        for route in ("/history", "/analytics", "/docs", "/openapi.json", "/swagger-assets/swagger-ui.css"):
            assert client.get(route, headers=AUTH).status_code == 404
    assert not demo.db_path.exists()


def test_demo_rate_limit_is_shared_and_expires(settings, monkeypatch):
    now = 0
    monkeypatch.setattr("backend.main.monotonic", lambda: now)
    demo = replace(settings, demo_mode=True, api_secret=TEST_SECRET, rate_limit=2)
    with TestClient(create_app(demo)) as client:
        assert client.post("/predict", json={"body": "hello"}).status_code == 401
        assert client.post("/predict", json={"body": "hello"}, headers=AUTH).status_code == 200
        request = {"emails": [{"body": "synthetic"}]}
        assert client.post("/predict/batch", json=request, headers=AUTH).status_code == 200
        now = 10
        blocked = client.post("/predict/batch", json=request, headers=AUTH)
        assert blocked.status_code == 429
        assert blocked.headers["Retry-After"] == "50"
        now = 60
        assert client.post("/predict/batch", json=request, headers=AUTH).status_code == 200
