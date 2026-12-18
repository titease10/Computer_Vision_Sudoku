"""Tests de l'API REST (FastAPI TestClient : pas de serveur à lancer, vrais modèles de models/)."""
import base64
import random

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from sudoku_cv import generator, synth
from sudoku_cv.config import ROOT

pytestmark = pytest.mark.skipif(not (ROOT / "models/grid_detector.pt").exists(), reason="poids absents")


@pytest.fixture(scope="module")
def client():
    from api.main import app

    with TestClient(app) as c:  # le `with` déclenche le chargement des modèles (lifespan)
        yield c


def _jpeg(img: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", img)[1].tobytes()


@pytest.fixture(scope="module")
def page():
    rng = random.Random(7)
    puzzles = [generator.new_puzzle("easy", rng) for _ in range(2)]
    photo = synth.photograph(synth.render_page([p for p, _ in puzzles], rng), synth.PRESETS["easy"], rng)
    return photo, [s for _, s in puzzles]


def test_health_and_info(client):
    assert client.get("/health").json()["models_loaded"] is True
    info = client.get("/info").json()
    assert info["models"]["digit_classifier"]["size_mb"] > 0


def test_solve_two_grids(client, page):
    photo, solutions = page
    r = client.post("/v1/solve", files={"image": ("p.jpg", _jpeg(photo), "image/jpeg")}, params={"render": True})
    assert r.status_code == 200
    assert "X-Process-Time-ms" in r.headers and "X-Request-ID" in r.headers
    body = r.json()
    assert body["n_grids"] == 2 and body["n_solved"] == 2
    found = [g["solution"] for g in body["grids"]]
    assert all(s in found for s in solutions)
    assert set(body["grids"][0]["timings_ms"]) >= {"detect", "warp", "classify", "solve", "total"}
    assert cv2.imdecode(np.frombuffer(base64.b64decode(body["render_jpeg"]), np.uint8), cv2.IMREAD_COLOR) is not None


def test_no_grid(client):
    blank = np.full((400, 400, 3), 230, np.uint8)
    body = client.post("/v1/solve", files={"image": ("b.jpg", _jpeg(blank), "image/jpeg")}).json()
    assert body["status"] == "no_grid" and body["n_solved"] == 0


@pytest.mark.parametrize("data,ctype,code", [
    (b"pas une image", "image/jpeg", 400),
    (b"", "image/jpeg", 400),
    (b"%PDF-1.4", "application/pdf", 415),
])
def test_bad_uploads(client, data, ctype, code):
    r = client.post("/v1/solve", files={"image": ("x", data, ctype)})
    assert r.status_code == code and "detail" in r.json()


def test_too_big(client, monkeypatch):
    from api import main

    monkeypatch.setitem(main.cfg["api"], "max_upload_mb", 0.001)
    r = client.post("/v1/solve", files={"image": ("p.jpg", b"0" * 5000, "image/jpeg")})
    assert r.status_code == 413


def test_missing_file(client):
    assert client.post("/v1/solve").status_code == 422


def test_classify(client):
    cell = np.full((64, 64, 3), 255, np.uint8)
    cv2.putText(cell, "7", (18, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 4)
    b64 = base64.b64encode(cv2.imencode(".png", cell)[1].tobytes()).decode()
    body = client.post("/v1/classify", json={"images": [b64], "probs": True}).json()
    assert body["pred"] == [7] and len(body["probs"][0]) == 10
    assert client.post("/v1/classify", json={"images": ["xx"]}).status_code == 400
    assert client.post("/v1/classify", json={"images": []}).status_code == 422


def test_remote_pipeline_roundtrip(client, page):
    """Le client RemotePipeline rend le même PipelineResult qu'en local (transport : TestClient)."""
    from sudoku_cv.remote import RemotePipeline

    photo, solutions = page
    remote = RemotePipeline("http://testserver")
    remote.client.http = client  # TestClient a la même interface qu'httpx.Client
    results = remote.run_all(photo)
    assert [r.solution for r in results if r.solution] and all(r.solution in solutions for r in results if r.solution)
    assert results[0].points.shape == (10, 10, 2) and results[0].flat is not None
    assert remote.classifier.predict_probs([np.full((64, 64, 3), 255, np.uint8)]).shape == (1, 10)
