"""Client de l'API REST : même interface que SudokuPipeline, mais le calcul se fait sur le serveur.

    pipe = RemotePipeline("http://localhost:8000")
    res = pipe.run(image)          # PipelineResult, comme en local
    pipe.classifier.predict_probs(cases)

L'application l'utilise dès que la variable SUDOKU_API_URL est définie.
"""
from __future__ import annotations

import base64
import time
from typing import Optional

import cv2
import httpx
import numpy as np

from sudoku_cv.pipeline import PipelineResult
from sudoku_cv.serialize import result_from_dict


class APIError(RuntimeError):
    pass


class _Client:
    def __init__(self, base_url: str, timeout: float, retries: int):
        self.base_url = base_url.rstrip("/")
        self.http = httpx.Client(timeout=timeout)
        self.retries = retries
        self.last_latency_ms: Optional[float] = None  # aller-retour complet de la dernière requête

    def request(self, method: str, path: str, **kwargs) -> dict:
        """Requête avec nouvel essai sur erreur réseau ou 5xx (service qui redémarre, cold start du cloud)."""
        for attempt in range(self.retries + 1):
            t0 = time.perf_counter()
            try:
                r = self.http.request(method, self.base_url + path, **kwargs)
            except httpx.TransportError as exc:
                if attempt == self.retries:
                    raise APIError(f"API injoignable ({self.base_url}) : {exc}") from exc
            else:
                self.last_latency_ms = (time.perf_counter() - t0) * 1000
                if r.status_code < 500 or attempt == self.retries:
                    if r.status_code >= 400:
                        try:
                            detail = r.json().get("detail", r.text)
                        except ValueError:
                            detail = r.text
                        raise APIError(f"API {r.status_code} : {detail}")
                    return r.json()
            time.sleep(0.5 * 2 ** attempt)
        raise APIError("API : échec")  # pragma: no cover


class RemoteClassifier:
    def __init__(self, client: _Client):
        self.client = client

    def predict_probs(self, cells: list[np.ndarray]) -> np.ndarray:
        images = [base64.b64encode(cv2.imencode(".png", c)[1].tobytes()).decode("ascii") for c in cells]
        out = self.client.request("POST", "/v1/classify", json={"images": images, "probs": True})
        return np.asarray(out["probs"], dtype=np.float32)


class RemotePipeline:
    def __init__(self, base_url: str, timeout: float = 60.0, retries: int = 2, options: Optional[dict] = None):
        self.client = _Client(base_url, timeout, retries)
        self.options = options or {}  # rotations / repair : réglages du pipeline pour chaque requête
        self.classifier = RemoteClassifier(self.client)
        self.base_url = self.client.base_url

    def health(self) -> dict:
        return self.client.request("GET", "/health")

    def solve(self, image: np.ndarray, all_grids: bool = True, include_flat: bool = True) -> dict:
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise APIError("encodage de la photo impossible")
        return self.client.request("POST", "/v1/solve", params={"all_grids": all_grids, "include_flat": include_flat, **self.options},
                                   files={"image": ("photo.jpg", buf.tobytes(), "image/jpeg")})

    def run_all(self, image: np.ndarray) -> list[PipelineResult]:
        body = self.solve(image, all_grids=True)
        return [self._result(g) for g in body["grids"]]

    def run(self, image: np.ndarray) -> PipelineResult:
        body = self.solve(image, all_grids=False)
        return self._result(body["grids"][0])

    def _result(self, g: dict) -> PipelineResult:
        res = result_from_dict(g)
        res.timings["network"] = max(0.0, (self.client.last_latency_ms or 0) / 1000 - res.timings.get("total", 0))
        return res
