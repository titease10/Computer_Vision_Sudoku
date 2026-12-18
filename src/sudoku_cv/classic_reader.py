"""Lecteur de chiffres « classique », sans réseau de neurones : HOG + k plus proches voisins.

Sert de référence dans la comparaison des approches (scripts/benchmark.py) : avec la localisation
OpenCV, il forme un pipeline 100 % traitement d'image classique. Même interface que DigitClassifier
(`predict_probs`), donc il se branche tel quel dans SudokuPipeline.

HOG (histogrammes d'orientation du gradient) calculé avec Sobel et cartToPolar : OpenCV 5 a déplacé
cv2.HOGDescriptor dans le module contrib.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

SIDE = 32  # taille de travail
CELLS = 4  # grille 4x4 de cellules HOG
BINS = 9


def features(cell: np.ndarray) -> np.ndarray:
    """Case BGR ou niveaux de gris -> vecteur HOG (4x4 cellules x 9 orientations) + pixels 12x12."""
    g = cell if cell.ndim == 2 else cell.min(axis=2)
    g = cv2.resize(g, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-3)  # insensible à la luminosité et au contraste
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180  # gradient non orienté
    bins = np.minimum((ang / (180 / BINS)).astype(int), BINS - 1)
    step = SIDE // CELLS
    hog = np.zeros((CELLS, CELLS, BINS), np.float32)
    for i in range(CELLS):
        for j in range(CELLS):
            b = bins[i * step:(i + 1) * step, j * step:(j + 1) * step].ravel()
            m = mag[i * step:(i + 1) * step, j * step:(j + 1) * step].ravel()
            hog[i, j] = np.bincount(b, weights=m, minlength=BINS)
    hog = hog.ravel() / (np.linalg.norm(hog) + 1e-6)
    pix = cv2.resize(g, (12, 12), interpolation=cv2.INTER_AREA).ravel()
    pix = pix / (np.linalg.norm(pix) + 1e-6)
    return np.concatenate([hog, 0.5 * pix]).astype(np.float32)


class ClassicDigitReader:
    def __init__(self, k: int = 7):
        self.k = k
        self.X: Optional[np.ndarray] = None
        self.y: Optional[np.ndarray] = None

    def fit_folder(self, folder: Path, per_class: int = 600, seed: int = 0) -> "ClassicDigitReader":
        """Apprend sur un dossier YOLO-cls (folder/<classe>/*.png), `per_class` exemples par classe."""
        rng = np.random.default_rng(seed)
        X, y = [], []
        for c in range(10):
            files = sorted((folder / str(c)).glob("*.png"))
            for p in rng.choice(files, min(per_class, len(files)), replace=False):
                X.append(features(cv2.imread(str(p))))
                y.append(c)
        self.X, self.y = np.stack(X), np.array(y)
        return self

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, X=self.X.astype(np.float16), y=self.y.astype(np.uint8), k=self.k)

    @classmethod
    def load(cls, path: Path) -> "ClassicDigitReader":
        d = np.load(path)
        r = cls(int(d["k"]))
        r.X, r.y = d["X"].astype(np.float32), d["y"].astype(int)
        return r

    def predict_probs(self, cells: list[np.ndarray]) -> np.ndarray:
        """Vote des k plus proches voisins (distance euclidienne), pondéré par 1/distance -> (n, 10)."""
        q = np.stack([features(c) for c in cells])
        d2 = (q ** 2).sum(1)[:, None] + (self.X ** 2).sum(1)[None, :] - 2 * q @ self.X.T
        idx = np.argpartition(d2, self.k, axis=1)[:, : self.k]
        dist = np.sqrt(np.maximum(np.take_along_axis(d2, idx, axis=1), 0))
        w = 1 / (dist + 1e-3)
        probs = np.full((len(cells), 10), 1e-3, np.float32)
        for c in range(10):
            probs[:, c] += (w * (self.y[idx] == c)).sum(1)
        return probs / probs.sum(1, keepdims=True)
