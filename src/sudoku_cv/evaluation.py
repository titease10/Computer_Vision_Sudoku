"""Jeux d'évaluation et métriques, partagés par scripts/benchmark.py, eval_steps.py et evaluate_folder.py.

Un échantillon = une image + la liste de ses grilles vraies (81 chiffres, 0 = vide). Une photo à une grille
passe par `pipe.run` (première grille résolue), une photo à plusieurs grilles par `pipe.run_all`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from sudoku_cv.solver import solve

Grid = list[list[int]]


def grid_from_str(s: str) -> Grid:
    return [[int(s[9 * r + c]) for c in range(9)] for r in range(9)]


@dataclass
class Sample:
    name: str
    dataset: str  # test, screenshot_dark, handwritten, group...
    path: Path
    grids: list[Grid]
    category: str = ""  # sous-type (source de la photo, type de prise de vue)
    corners: Optional[np.ndarray] = None  # 4 coins vrais (photos de test), pour l'erreur de localisation
    transform: Optional[Callable[[np.ndarray], np.ndarray]] = None  # perturbation appliquée à la volée
    solutions: list[Grid] = field(default_factory=list)

    def __post_init__(self):
        self.solutions = [solve(g) for g in self.grids]
        if any(s is None for s in self.solutions):
            raise ValueError(f"{self.name} : une grille vraie n'a pas de solution")

    def load(self) -> np.ndarray:
        img = cv2.imread(str(self.path))
        if img is None:
            raise FileNotFoundError(self.path)
        return self.transform(img) if self.transform else img


# ------------------------------------------------------------------ jeux
def test_photos(grid_dir: Path, split: str = "test") -> list[Sample]:
    """Les photos de test réelles (jamais vues à l'entraînement), avec grille et coins vrais."""
    infos = json.loads((grid_dir / "corners.json").read_text(encoding="utf-8"))
    return [Sample(name, split, grid_dir / "images" / split / f"{name}.jpg", [grid_from_str(i["grid"])],
                   category=i["source"], corners=np.asarray(i["corners"], np.float32))
            for name, i in sorted(infos.items()) if i["split"] == split]


def stress_sets(stress_dir: Path) -> list[Sample]:
    truth_path = stress_dir / "truth.json"
    if not truth_path.exists():
        return []
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    return [Sample(name, t["set"], stress_dir / t["path"], [grid_from_str(g) for g in t["grids"]], category=t["set"])
            for name, t in sorted(truth.items())]


def group_photos(folder: Path, labels: Path) -> list[Sample]:
    """Photos du groupe : labels/group_photos.json = {"fichier.jpg": {"type": ..., "checked": true, "grids": [...]}}.

    Seules les photos dont l'étiquette a été vérifiée à la main (checked) comptent.
    """
    if not labels.exists():
        return []
    entries = json.loads(labels.read_text(encoding="utf-8"))
    out = []
    for name, e in sorted(entries.items()):
        if name.startswith("_") or not e.get("checked") or not e.get("grids") or not (folder / name).exists():
            continue
        out.append(Sample(Path(name).stem, "group", folder / name, [grid_from_str(g) for g in e["grids"]],
                          category=e.get("type", "group")))
    return out


# perturbations des vraies photos de test : robustesse par type de prise de vue
def _blur(img):
    return cv2.GaussianBlur(img, (0, 0), 2.5)


def _noise(img):
    rng = np.random.default_rng(0)
    return np.clip(img.astype(np.float32) + rng.normal(0, 18, img.shape), 0, 255).astype(np.uint8)


def _dark(img):
    return np.clip(img.astype(np.float32) * 0.35 + 5, 0, 255).astype(np.uint8)


def _lowres(img):
    s = 320 / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def _jpeg(img):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 15])[1], cv2.IMREAD_COLOR)


def _rot180(img):
    return cv2.rotate(img, cv2.ROTATE_180)


PERTURBATIONS = {"blur": _blur, "noise": _noise, "dark": _dark, "lowres": _lowres, "jpeg_q15": _jpeg, "rot180": _rot180}


def perturbed(samples: list[Sample]) -> list[Sample]:
    """Chaque photo de test, une fois par perturbation (les coins vrais ne servent plus : géométrie changée)."""
    return [Sample(f"{s.name}~{p}", f"test_{p}", s.path, s.grids, category=p, transform=f)
            for p, f in PERTURBATIONS.items() for s in samples]


# ------------------------------------------------------------------ métriques
def corner_error(res, truth: np.ndarray) -> Optional[float]:
    """Erreur max des 4 coins, en fraction du côté de la grille (invariante à la rotation choisie)."""
    if res is None or res.points is None:
        return None
    p = res.points
    pred = np.array([p[0, 0], p[0, 9], p[9, 9], p[9, 0]], np.float32)
    side = np.mean([np.linalg.norm(truth[i] - truth[(i + 1) % 4]) for i in range(4)])
    d = np.linalg.norm(truth[:, None] - pred[None], axis=2).min(axis=1)
    return float(d.max() / side)


def evaluate_sample(pipe, s: Sample) -> dict:
    image = s.load()
    multi = len(s.grids) > 1
    results = pipe.run_all(image) if multi else [pipe.run(image)]
    solutions = [r.solution for r in results if r.status == "solved"]
    solved = [sol in solutions for sol in s.solutions]
    wrong = sum(1 for sol in solutions if sol not in s.solutions)

    # pour chaque grille vraie, la lecture qui lui ressemble le plus
    pairs, cells_ok = [], []
    for truth in s.grids:
        t = np.asarray(truth).ravel()
        best, best_ok = None, -1
        for r in results:
            if r.raw_grid is not None:
                ok = int((np.asarray(r.raw_grid).ravel() == t).sum())
                if ok > best_ok:
                    best, best_ok = r, ok
        cells_ok.append(max(best_ok, 0))
        if best is not None:
            pairs += list(zip(t.tolist(), np.asarray(best.raw_grid).ravel().tolist()))
    t_all = np.concatenate([np.asarray(g).ravel() for g in s.grids])
    first = results[0]
    timings = {k: float(np.mean([r.timings.get(k, 0.0) for r in results])) for k in ("warp", "classify", "solve")}
    timings["detect"] = first.timings.get("detect", 0.0)
    timings["total"] = max(r.timings.get("total", 0.0) for r in results)
    return {
        "name": s.name, "dataset": s.dataset, "category": s.category, "n_grids_true": len(s.grids),
        "n_grids_found": sum(r.status != "no_grid" for r in results),
        "grids_solved": int(sum(solved)), "all_solved": all(solved), "wrong_solutions": wrong,
        "ambiguous": sum(r.status == "ambiguous" for r in results),
        "cells_correct": int(sum(cells_ok)), "cells_total": 81 * len(s.grids),
        "digits_total": int((t_all > 0).sum()), "empty_total": int((t_all == 0).sum()),
        "digits_correct": sum(1 for a, b in pairs if a > 0 and a == b),
        "empty_correct": sum(1 for a, b in pairs if a == 0 and b == 0),
        "pairs": pairs, "rotation": first.rotation, "orientations_tried": first.orientations_tried, "repaired": len(first.repaired),
        "corner_error": corner_error(first, s.corners) if s.corners is not None and not multi else None,
        "timings": timings,
    }


def summarize(rows: list[dict]) -> dict:
    """Métriques agrégées d'un ensemble de lignes `evaluate_sample`."""
    if not rows:
        return {}
    n_grids = sum(r["n_grids_true"] for r in rows)
    totals = np.array([r["timings"]["total"] for r in rows]) * 1000
    corners = [r["corner_error"] for r in rows if r["corner_error"] is not None]
    out = {
        "n_images": len(rows),
        "n_grids": n_grids,
        "grid_found_rate": sum(min(r["n_grids_found"], r["n_grids_true"]) for r in rows) / n_grids,
        "cell_accuracy": sum(r["cells_correct"] for r in rows) / sum(r["cells_total"] for r in rows),
        "digit_accuracy": sum(r["digits_correct"] for r in rows) / max(1, sum(r["digits_total"] for r in rows)),
        "empty_accuracy": sum(r["empty_correct"] for r in rows) / max(1, sum(r["empty_total"] for r in rows)),
        "solved_rate": sum(r["grids_solved"] for r in rows) / n_grids,
        "image_all_solved_rate": float(np.mean([r["all_solved"] for r in rows])),
        "wrong_solution_rate": sum(r["wrong_solutions"] for r in rows) / n_grids,
        "ambiguous_rate": sum(r.get("ambiguous", 0) for r in rows) / n_grids,
        "latency_ms_mean": float(totals.mean()),
        "latency_ms_p50": float(np.percentile(totals, 50)),
        "latency_ms_p95": float(np.percentile(totals, 95)),
    }
    for k in ("detect", "warp", "classify", "solve"):
        out[f"step_ms_{k}"] = float(np.mean([r["timings"][k] for r in rows]) * 1000)
    if corners:
        out["corner_ok_rate"] = float(np.mean([c < 0.03 for c in corners]))
        out["corner_error_median"] = float(np.median(corners))
    return out


def confusion(rows: list[dict]) -> np.ndarray:
    """Matrice 10x10 [vrai, lu] (0 = vide) sur toutes les cases lues."""
    m = np.zeros((10, 10), int)
    for r in rows:
        for a, b in r["pairs"]:
            m[a, b] += 1
    return m
