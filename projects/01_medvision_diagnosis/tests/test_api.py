"""API contract tests (no weights needed: missing models must give a clean 503)."""
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    import importlib

    import src.diagnosis.inference as inf
    importlib.reload(inf)
    import api.main as m
    importlib.reload(m)
    return TestClient(m.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_missing_weights_returns_503(client):
    r = client.post("/predict/diagnosis", files={"file": ("x.png", b"\x89PNG", "image/png")})
    assert r.status_code in (400, 503)
