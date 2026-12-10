import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import src.monitoring as monitoring
from src.app import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    # write test logs to a temp file, not the real logs/requests.jsonl
    monkeypatch.setattr(monitoring, "LOG_PATH", tmp_path / "requests.jsonl")
    with TestClient(app) as c:          # "with" runs startup -> model loads once
        yield c


@pytest.fixture
def real_image():
    d = np.load("data/test_1000.npz")
    return (d["x"][0] / 255.0).tolist(), int(d["y"][0])


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_valid(client, real_image):
    img, label = real_image
    r = client.post("/predict", json={"image": img})
    assert r.status_code == 200
    body = r.json()
    assert len(body["probabilities"]) == 10
    assert sum(body["probabilities"]) == pytest.approx(1.0, abs=1e-4)
    assert 0 <= body["prediction"] <= 9
    assert body["confidence"] == pytest.approx(max(body["probabilities"]))
    assert body["prediction"] == label


def test_predict_wrong_shape_400(client):
    r = client.post("/predict", json={"image": [[0.5] * 28] * 27})
    assert r.status_code == 400
    assert "shape" in r.json()["detail"]


def test_predict_out_of_range_400(client):
    r = client.post("/predict", json={"image": [[2.0] * 28] * 28})
    assert r.status_code == 400
    assert "[0, 1]" in r.json()["detail"]


def test_predict_missing_field_400(client):
    r = client.post("/predict", json={"wrong": 1})
    assert r.status_code == 400


def test_predict_writes_log_line(client, real_image):
    img, _ = real_image
    client.post("/predict", json={"image": img})
    lines = monitoring.LOG_PATH.read_text().strip().splitlines()
    record = json.loads(lines[-1])
    for key in ("time", "input_hash", "prediction", "confidence", "latency_ms"):
        assert key in record