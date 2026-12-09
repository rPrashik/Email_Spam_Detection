import logging
from email.message import EmailMessage

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.schemas import EmlPrediction, Prediction


def test_health_docs_and_model_info(client):
    assert client.get("/health").json() == {"status": "ready"}
    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "/swagger-assets/swagger-ui-bundle.js" in docs.text
    assert client.get("/swagger-assets/swagger-ui-bundle.js").status_code == 200
    assert "/predict/eml" in client.get("/openapi.json").json()["paths"]
    assert client.get("/model-info").json()["limits"]["max_batch"] == 2


def test_startup_failure(settings, monkeypatch):
    def broken():
        raise RuntimeError("secret")

    monkeypatch.setattr("backend.main.Predictor", broken)
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json={"body": "hello"}).status_code == 503


@pytest.mark.parametrize("payload,status", [
    ({}, 422), ({"subject": "   "}, 422), ({"body": 123}, 422), ({"body": "x" * 151}, 413),
    ({"body": "x" * 5000}, 413),
])
def test_predict_validation(client, payload, status):
    assert client.post("/predict", json=payload).status_code == status
    assert client.get("/analytics").json()["total"] == 0


def test_predictions_and_privacy(client, settings, caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    secret = "NEVER-PERSIST-THIS-SUBJECT"
    response = client.post("/predict", json={"subject": secret, "body": "Line two"})
    assert response.status_code == 200
    result = Prediction.model_validate(response.json())
    assert result.char_count == len(secret + " Line two")
    assert client.post("/predict", json={"subject": [secret]}).status_code == 422
    assert secret not in client.post("/predict", json={"unexpected": secret}).text
    assert secret not in caplog.text
    assert "predictions_saved" in caplog.text
    assert secret not in client.get("/history").text
    assert all(secret.encode() not in path.read_bytes() for path in settings.db_path.parent.iterdir())


def test_batch(client):
    emails = [{"body": "hello"}, {"body": "claim your prize"}]
    response = client.post("/predict/batch", json={"emails": emails})
    assert response.status_code == 200
    assert [Prediction.model_validate(item).source for item in response.json()] == ["CSV", "CSV"]
    assert client.post("/predict/batch", json={"emails": []}).status_code == 422
    assert client.post("/predict/batch", json={"emails": emails * 2}).status_code == 413
    assert client.get("/history?page=2&page_size=1").json()["total"] == 2
    assert client.get("/history?page=1%20OR%201=1").status_code == 422


@pytest.mark.parametrize("html_only", [False, True])
def test_eml(client, html_only):
    message = EmailMessage()
    message["Subject"] = "Status"
    if not html_only:
        message.set_content("Plain preferred")
        message.add_alternative("<p>Other</p>", subtype="html")
    else:
        message.set_content("<p>Hello</p><script>hidden()</script><a href='https://example.invalid'>text</a>",
                            subtype="html")
    message.add_attachment("ignore", filename="extra.txt")
    response = client.post("/predict/eml", files={"file": ("email.eml", message.as_bytes())})
    assert response.status_code == 200
    output = EmlPrediction.model_validate(response.json())
    assert output.subject == "Status"
    assert output.body.strip() == ("Hello text" if html_only else "Plain preferred")
    assert output.prediction.source == "EML"


@pytest.mark.parametrize("name,raw,status", [
    ("bad.eml", b"no headers", 422), ("bad.eml", b"x" * 1025, 413),
    ("bad.txt", b"Subject: status\n\nhello", 415),
])
def test_bad_eml(client, name, raw, status):
    assert client.post("/predict/eml", files={"file": (name, raw)}).status_code == status
