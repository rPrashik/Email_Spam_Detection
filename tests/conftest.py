import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.predictor import Predictor


@pytest.fixture(scope="session")
def predictor():
    return Predictor()


@pytest.fixture
def settings(tmp_path):
    return Settings(tmp_path / "predictions.db", max_chars=150, max_batch=2, max_upload=1024)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as client:
        yield client
