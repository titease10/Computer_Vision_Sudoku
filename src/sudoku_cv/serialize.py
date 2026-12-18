"""Conversion PipelineResult <-> JSON, partagée par l'API (api/main.py) et son client (remote.py)."""
from __future__ import annotations

import base64
from typing import Any, Optional

import cv2
import numpy as np

from sudoku_cv.pipeline import PipelineResult


def encode_png(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("encodage PNG impossible")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def encode_jpeg(image: np.ndarray, quality: int = 88) -> str:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("encodage JPEG impossible")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_image(data: str | bytes) -> Optional[np.ndarray]:
    """Base64 (avec ou sans préfixe data:) ou octets bruts -> image BGR, None si illisible."""
    if isinstance(data, str):
        data = base64.b64decode(data.split(",", 1)[-1])
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def _list(a: Optional[np.ndarray], digits: int = 3) -> Optional[list]:
    return None if a is None else np.round(np.asarray(a, dtype=np.float64), digits).tolist()


def result_to_dict(res: PipelineResult, include_flat: bool = False, scale: float = 1.0) -> dict[str, Any]:
    """Résultat d'une grille -> dict JSON. `scale` ramène les coordonnées à la taille de la photo envoyée
    (l'API réduit les très grandes photos avant traitement)."""
    inv = 1.0 / scale
    return {
        "index": res.index,
        "n_grids": res.n_grids,
        "status": res.status,
        "bbox": _list(None if res.bbox is None else np.asarray(res.bbox) * inv, 1),
        "bbox_conf": round(float(res.bbox_conf), 4),
        "rotation": res.rotation,
        "orientations_tried": res.orientations_tried,
        "warp": res.warp,
        "raw_grid": res.raw_grid,
        "grid": res.grid,
        "solution": res.solution,
        "confidence": _list(res.confidence),
        "repaired": [list(map(int, c)) for c in res.repaired],
        "ambiguous": [list(map(int, c)) for c in res.ambiguous],
        "points": _list(None if res.points is None else res.points * inv, 1),
        "timings_ms": {k: round(v * 1000, 1) for k, v in res.timings.items()},
        "flat_png": encode_png(res.flat) if include_flat and res.flat is not None else None,
    }


def result_from_dict(d: dict[str, Any]) -> PipelineResult:
    """dict JSON (réponse de l'API) -> PipelineResult, pour que l'application l'utilise comme un résultat local."""
    arr = lambda v, dt=np.float32: None if v is None else np.asarray(v, dtype=dt)  # noqa: E731
    return PipelineResult(
        status=d["status"],
        bbox=arr(d.get("bbox")),
        bbox_conf=float(d.get("bbox_conf") or 0.0),
        rotation=int(d.get("rotation") or 0),
        orientations_tried=int(d.get("orientations_tried") or 0),
        warp=str(d.get("warp") or ""),
        raw_grid=d.get("raw_grid"),
        grid=d.get("grid"),
        solution=d.get("solution"),
        confidence=arr(d.get("confidence")),
        repaired=[tuple(c) for c in d.get("repaired") or []],
        ambiguous=[tuple(c) for c in d.get("ambiguous") or []],
        flat=decode_image(d["flat_png"]) if d.get("flat_png") else None,
        points=arr(d.get("points")),
        timings={k: v / 1000 for k, v in (d.get("timings_ms") or {}).items()},
        n_grids=int(d.get("n_grids") or 0),
        index=int(d.get("index") or 0),
    )
