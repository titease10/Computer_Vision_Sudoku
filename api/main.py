"""API REST du solveur de sudoku : le modèle servi par HTTP, consommé par l'application.

Lancement :
    uvicorn api.main:app --host 0.0.0.0 --port 8000
    # documentation interactive : http://localhost:8000/docs

Routes :
    GET  /health        état du service (modèles chargés ou non)
    GET  /info          modèles servis (taille, empreinte SHA-256), réglages du pipeline, version
    POST /v1/solve      photo (multipart, champ « image ») -> grilles lues, solutions, temps par étape
    POST /v1/classify   cases en base64 -> chiffre lu et confiance (sert au jeu de l'application)

Gestion des erreurs : 400 image illisible, 413 fichier trop gros, 415 format non géré, 422 paramètres
invalides, 503 modèles pas encore chargés. Chaque réponse porte X-Request-ID et X-Process-Time-ms.
"""
from __future__ import annotations

import hashlib
import logging
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sudoku_cv.cells import preprocess_cell  # noqa: E402
from sudoku_cv.config import load_config  # noqa: E402
from sudoku_cv.pipeline import SudokuPipeline, render_solutions  # noqa: E402
from sudoku_cv.serialize import decode_image, encode_jpeg, result_to_dict  # noqa: E402

VERSION = "1.0.0"
ACCEPTED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp", "application/octet-stream"}
MAX_CELLS = 200

log = logging.getLogger("sudoku_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

cfg = load_config()
state: dict = {"pipe": None, "error": None, "models": {}}
lock = threading.Lock()  # un seul passage dans les modèles à la fois (PyTorch CPU utilise déjà tous les cœurs)


def _model_info(path: Optional[Path]) -> dict:
    if path is None or not Path(path).exists():
        return {}
    data = Path(path).read_bytes()
    return {"file": Path(path).name, "size_mb": round(len(data) / 1e6, 2), "sha256": hashlib.sha256(data).hexdigest()[:16]}


def load_models() -> None:
    t0 = time.perf_counter()
    try:
        state["pipe"] = SudokuPipeline.from_config(cfg)
        if cfg["models"]["source"] == "local":
            state["models"] = {"grid_detector": _model_info(cfg.path("models", "grid_weights")),
                               "digit_classifier": _model_info(cfg.path("models", "digit_weights"))}
        # premier appel à vide : charge les noyaux PyTorch pour que la 1re vraie requête ne soit pas pénalisée
        state["pipe"].run(np.full((480, 480, 3), 255, np.uint8))
        log.info("modèles chargés en %.1f s", time.perf_counter() - t0)
    except Exception as exc:  # l'API démarre quand même : /health le signale, /v1/* répond 503
        state["error"] = f"{type(exc).__name__}: {exc}"
        log.exception("chargement des modèles impossible")


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_models()
    yield


app = FastAPI(title="Snap Sudoku API", version=VERSION, lifespan=lifespan,
              description="Photo d'un sudoku papier -> grille lue et solution. Cascade YOLO11n -> OpenCV -> YOLO11n-cls -> solveur.")
app.add_middleware(CORSMiddleware, allow_origins=cfg["api"]["cors_origins"], allow_methods=["GET", "POST"],
                   allow_headers=["*"], expose_headers=["X-Request-ID", "X-Process-Time-ms"])


@app.middleware("http")
async def timing(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # erreur imprévue : réponse JSON propre plutôt qu'une trace
        log.exception("erreur interne [%s]", request_id)
        response = JSONResponse({"detail": "erreur interne", "request_id": request_id}, status_code=500)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-ms"] = f"{ms:.1f}"
    log.info("%s %s %d %.0f ms [%s]", request.method, request.url.path, response.status_code, ms, request_id)
    return response


def _pipe() -> SudokuPipeline:
    if state["pipe"] is None:
        raise HTTPException(503, f"modèles non chargés : {state['error'] or 'chargement en cours'}")
    return state["pipe"]


@app.get("/health")
def health():
    return {"status": "ok" if state["pipe"] is not None else "degraded", "models_loaded": state["pipe"] is not None,
            "error": state["error"]}


@app.get("/info")
def info():
    p = cfg["pipeline"]
    return {"version": VERSION, "model_source": cfg["models"]["source"], "models": state["models"],
            "pipeline": {k: p[k] for k in ("try_rotations", "repair", "detector_conf", "max_grids", "device")},
            "max_upload_mb": cfg["api"]["max_upload_mb"]}


@app.post("/v1/solve")
async def solve_photo(
    image: UploadFile = File(..., description="photo JPEG/PNG du sudoku"),
    all_grids: bool = Query(True, description="toutes les grilles de la photo, ou seulement la première résolue"),
    render: bool = Query(False, description="renvoyer la photo annotée (JPEG base64)"),
    include_flat: bool = Query(False, description="renvoyer la grille redressée (PNG base64)"),
    rotations: Optional[bool] = Query(None, description="lire dans les 4 orientations (défaut : config)"),
    repair: Optional[bool] = Query(None, description="réparation par les règles du sudoku (défaut : config)"),
):
    if image.content_type and image.content_type not in ACCEPTED_TYPES:
        raise HTTPException(415, f"format non géré : {image.content_type} (JPEG ou PNG attendu)")
    max_bytes = int(cfg["api"]["max_upload_mb"] * 1024 * 1024)
    data = await image.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"fichier trop gros (max {cfg['api']['max_upload_mb']} Mo)")
    if not data:
        raise HTTPException(400, "fichier vide")
    img = decode_image(data)
    if img is None:
        raise HTTPException(400, "image illisible")

    h, w = img.shape[:2]
    scale = min(1.0, cfg["api"]["max_side"] / max(h, w))
    work = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
    pipe = _pipe()
    t0 = time.perf_counter()
    with lock:
        saved = pipe.try_rotations, pipe.repair
        pipe.try_rotations = saved[0] if rotations is None else rotations
        pipe.repair = saved[1] if repair is None else repair
        try:
            results = pipe.run_all(work) if all_grids else [pipe.run(work)]
        finally:
            pipe.try_rotations, pipe.repair = saved
    model_ms = (time.perf_counter() - t0) * 1000

    grids = [result_to_dict(r, include_flat=include_flat, scale=scale) for r in results]
    solved = [g for g in grids if g["status"] == "solved"]
    # une grille déjà complète (solution imprimée) n'est ni un succès ni un échec : elle est signalée à part
    body = {
        "status": "solved" if solved else next((s for s in ("ambiguous", "unsolvable", "complete")
                                                 if any(g["status"] == s for g in grids)), "no_grid"),
        "n_grids": results[0].n_grids,
        "n_solved": len(solved),
        "image_size": [w, h],
        "processing_scale": round(scale, 4),
        "inference_ms": round(model_ms, 1),
        "grids": grids,
    }
    if render:
        body["render_jpeg"] = encode_jpeg(render_solutions(work, results))
    return body


class CellsIn(BaseModel):
    images: list[str] = Field(..., description="cases en PNG base64 (data URL acceptée)", min_length=1, max_length=MAX_CELLS)
    probs: bool = Field(False, description="renvoyer aussi les 10 probabilités de chaque case")


@app.post("/v1/classify")
def classify(body: CellsIn):
    pipe = _pipe()
    cells = []
    for k, s in enumerate(body.images):
        try:
            img = decode_image(s)
        except ValueError:
            img = None
        if img is None:
            raise HTTPException(400, f"image {k} illisible")
        cells.append(preprocess_cell(img))
    t0 = time.perf_counter()
    with lock:
        probs = pipe.classifier.predict_probs(cells)
    out = {"pred": probs.argmax(axis=1).tolist(), "conf": np.round(probs.max(axis=1), 3).tolist(),
           "ms": round((time.perf_counter() - t0) * 1000, 1), "n": len(cells), "model": "YOLO11n-cls"}
    if body.probs:
        out["probs"] = np.round(probs, 5).tolist()
    return out
