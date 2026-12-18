"""Enchaînement des étapes : photo -> cases -> chiffres -> solution -> rendu."""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union

import cv2
import numpy as np

from sudoku_cv.cells import preprocess_cell, split_cells
from sudoku_cv.solver import count_solutions, is_valid_grid, solve
from sudoku_cv.warp import WARP_SIZE, dewarp_grid, find_grid_corners, warp_grid

# Façons de localiser la grille, comparées dans scripts/benchmark.py :
#   cascade : cadre YOLO, puis coins OpenCV dans le cadre et suivi des traits (pages courbées)
#   opencv  : coins OpenCV sur toute la photo, puis suivi des traits (pas de détecteur)
#   bbox    : cadre YOLO seul, redressé tel quel par homographie (pas d'OpenCV pour les coins)
LOCALIZATIONS = ("cascade", "opencv", "bbox")


def normalize_polarity(flat: np.ndarray) -> np.ndarray:
    """Grille sur fond sombre (capture d'écran en thème sombre, ardoise) -> inversée en fond clair.

    Le classifieur n'a vu que de l'encre foncée sur fond clair. Les cases sont en majorité vides, donc la
    médiane du canal le plus sombre est la couleur du fond. On n'inverse que si ce fond est plus proche des
    pixels les plus sombres que des plus clairs (encre plus claire que le fond). Un seuil absolu sur la
    médiane inversait à tort les photos simplement sous-exposées (fond clair mais à 70-90 niveaux).
    """
    dark = flat if flat.ndim == 2 else flat.min(axis=2)
    lo, med, hi = np.percentile(dark, [2, 50, 98])
    return 255 - flat if (med - lo) < (hi - med) else flat


@dataclass
class GridCells:
    cells: list[np.ndarray]  # 81 cases prétraitées (64x64 BGR), ligne par ligne
    flat: np.ndarray  # grille redressée 450x450
    points: np.ndarray  # 10x10x2 intersections de la grille dans la photo d'origine
    corners: Optional[np.ndarray] = None  # 4 coins trouvés (None pour le cadre YOLO seul)


def _homography_cells(image: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Redressement par une seule homographie : grille plate + 10x10 intersections dans la photo."""
    flat, _, m_inv = warp_grid(image, corners)
    step = (WARP_SIZE - 1) / 9
    regular = np.array([[(j * step, i * step) for j in range(10)] for i in range(10)], np.float32)
    points = cv2.perspectiveTransform(regular.reshape(-1, 1, 2), m_inv).reshape(10, 10, 2)
    return flat, points


def read_cells(image: np.ndarray, bbox: Optional[Sequence[float]] = None,
               localization: str = "cascade") -> Optional[GridCells]:
    """Photo -> 81 cases prêtes pour le classifieur. None si aucune grille n'est trouvée.

    localization="bbox" : les coins sont ceux du cadre YOLO, et la grille est redressée par une
    seule homographie (sans recherche de contour ni suivi des traits).
    """
    if localization == "bbox":
        if bbox is None:
            return None
        x1, y1, x2, y2 = (float(v) for v in bbox)
        flat, points = _homography_cells(image, np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32))
        corners = None
    else:
        corners = find_grid_corners(image, bbox=bbox)
        if corners is None:
            return None
        flat, points = dewarp_grid(image, corners)
    return _make_cells(flat, points, corners)


def _make_cells(flat: np.ndarray, points: np.ndarray, corners: Optional[np.ndarray]) -> GridCells:
    flat = normalize_polarity(flat)  # toutes les branches
    cells = [preprocess_cell(c) for c in split_cells(flat)]
    return GridCells(cells=cells, flat=flat, points=points, corners=corners)


@dataclass
class PipelineResult:
    # "solved", "ambiguous" (une autre lecture plausible donne une autre solution : à vérifier),
    # "unsolvable", "complete" (grille déjà remplie : rien à résoudre), "no_grid"
    status: str
    bbox: Optional[np.ndarray] = None  # bbox YOLO [x1, y1, x2, y2] (None : OpenCV seul)
    bbox_conf: float = 0.0
    rotation: int = 0  # nombre de quarts de tour (sens trigo) appliqués à la grille redressée
    raw_grid: Optional[list[list[int]]] = None  # lecture brute du classifieur
    grid: Optional[list[list[int]]] = None  # lecture après réparation
    solution: Optional[list[list[int]]] = None
    confidence: Optional[np.ndarray] = None  # (9, 9) confiance de la lecture brute
    repaired: list[tuple[int, int, int, int]] = field(default_factory=list)  # (ligne, col, avant, après)
    flat: Optional[np.ndarray] = None
    points: Optional[np.ndarray] = None  # 10x10x2, dans l'orientation de `grid`
    timings: dict[str, float] = field(default_factory=dict)
    n_grids: int = 0  # nombre de grilles détectées par YOLO sur la photo
    index: int = 0  # rang de la grille parmi les détections (0 = la plus sûre)
    orientations_tried: int = 0  # 1 si la lecture à 0° a suffi (sortie anticipée), 4 sinon
    warp: str = ""  # "dewarp" (suivi des traits), "homography" (repli sur les 4 coins) ou "bbox"
    probs: Optional[np.ndarray] = None  # (81, 10) probabilités du classifieur dans l'orientation retenue
    ambiguous: list[tuple[int, int, int, int]] = field(default_factory=list)  # (ligne, col, lu, autre lecture)


AMBIGUOUS_CONF = 0.9  # un chiffre lu sous cette confiance est mis à l'épreuve
AMBIGUOUS_MIN_ALT = 0.05  # autre lecture assez probable pour être prise au sérieux


def ambiguous_cells(grid: list[list[int]], probs: np.ndarray, conf: float = AMBIGUOUS_CONF,
                    min_alt: float = AMBIGUOUS_MIN_ALT) -> list[tuple[int, int, int, int]]:
    """Chiffres lus dont une autre lecture plausible donne, elle aussi, une grille à solution unique.

    Les règles du sudoku repèrent une case mal lue quand elle crée un doublon ou une grille insoluble.
    Mais un 1 lu « 2 » peut aussi donner une grille valide, à solution unique, et fausse. Dans ce cas
    deux solutions sont crédibles : on ne peut pas choisir à la place de l'utilisateur.
    """
    out = []
    for i in range(81):
        r, c = divmod(i, 9)
        read = grid[r][c]
        if read == 0 or probs[i, read] >= conf:
            continue
        for alt in np.argsort(-probs[i]):
            alt = int(alt)
            if alt in (0, read) or probs[i, alt] < min_alt:
                continue
            trial = [row[:] for row in grid]
            trial[r][c] = alt
            if is_valid_grid(trial) and count_solutions(trial, max_nodes=20_000) == 1:
                out.append((r, c, read, alt))
                break
    return out


EARLY_EXIT_SCORE = float(np.log(0.97))  # confiance moyenne (géométrique) des chiffres lus à 0°


def _grid_score(probs: np.ndarray) -> float:
    """Vraisemblance moyenne de la lecture, calculée sur les cases lues comme chiffres.

    Sert à choisir l'orientation : une grille à l'envers donne des chiffres peu
    reconnaissables (2, 3, 4, 5, 7) donc une confiance plus faible.
    """
    best = probs.max(axis=1)
    digits = probs.argmax(axis=1) > 0
    return float(np.log(best[digits] + 1e-6).mean()) if digits.any() else -np.inf


def repair_grid(
    probs: np.ndarray, n_suspects: int = 8, max_changes: int = 2, n_alternatives: int = 2,
    time_budget: float = 3.0, max_nodes: int = 20_000, min_alt_prob: float = 0.01,
) -> Optional[tuple[list[list[int]], list[tuple[int, int, int, int]]]]:
    """Corrige une lecture invalide en exploitant les règles du sudoku.

    Une vraie grille a exactement une solution. Si la lecture brute n'en a pas, on remplace
    les cases les moins sûres par leurs choix suivants du classifieur (au plus `max_changes`
    cases), en essayant les combinaisons de la plus probable à la moins probable.
    Retourne (grille réparée, changements) ou None si rien ne marche.

    Garde-fous : chaque vérification d'unicité est limitée à `max_nodes` nœuds de recherche, et la
    réparation entière à `time_budget` secondes. Une alternative à laquelle le classifieur donne moins de
    `min_alt_prob` n'est pas essayée : sur les photos dégradées, les réparations fausses remplaçaient
    justement une case par une valeur jugée quasi impossible (< 1 %), les justes jamais (docs/09). Une lecture très dégradée peut sinon bloquer le
    solveur plusieurs minutes (grille sans conflit visible mais sans solution).
    """
    deadline = time.perf_counter() + time_budget
    order = np.argsort(-probs, axis=1)
    grid = order[:, 0].copy()
    if count_solutions(grid.reshape(9, 9).tolist(), max_nodes=max_nodes) == 1:
        return grid.reshape(9, 9).tolist(), []

    logp = np.log(probs + 1e-9)
    suspects = np.argsort(probs.max(axis=1))[:n_suspects]
    candidates = []  # (coût en log-vraisemblance, [(case, nouvelle valeur), ...])
    for n in range(1, max_changes + 1):
        for cells in itertools.combinations(suspects, n):
            for alts in itertools.product(range(1, n_alternatives + 1), repeat=n):
                changes = [(int(c), int(order[c, a])) for c, a in zip(cells, alts)]
                if any(probs[c, v] < min_alt_prob for c, v in changes):
                    continue
                cost = sum(logp[c, grid[c]] - logp[c, v] for c, v in changes)
                candidates.append((cost, changes))
    for _, changes in sorted(candidates, key=lambda x: x[0]):
        if time.perf_counter() > deadline:
            return None
        g = grid.copy()
        for c, v in changes:
            g[c] = v
        g2 = g.reshape(9, 9).tolist()
        if is_valid_grid(g2) and count_solutions(g2, max_nodes=max_nodes) == 1:
            return g2, [(c // 9, c % 9, int(grid[c]), v) for c, v in changes]
    return None


def registry_weights(model: str, tracking_uri: str, alias: str = "champion") -> Path:
    """Télécharge (cache local MLflow) les poids d'un modèle du registry et renvoie best.pt."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    return Path(mlflow.artifacts.download_artifacts(f"models:/{model}@{alias}")) / "best.pt"


class SudokuPipeline:
    """Photo -> solution, avec le détecteur YOLO et le classifieur de cases YOLO-cls."""

    @classmethod
    def from_registry(cls, tracking_uri: str, alias: str = "champion", **kwargs) -> "SudokuPipeline":
        """Charge les deux modèles par leur alias dans le Model Registry MLflow."""
        return cls(registry_weights("sudoku-grid-detector", tracking_uri, alias),
                   registry_weights("sudoku-digit-classifier", tracking_uri, alias), **kwargs)

    @classmethod
    def from_config(cls, cfg=None, **overrides) -> "SudokuPipeline":
        """Charge le pipeline décrit par config/config.yaml (et les variables SUDOKU_*)."""
        from sudoku_cv.config import load_config

        cfg = cfg or load_config()
        p = cfg["pipeline"]
        kwargs = dict(device=p["device"], try_rotations=p["try_rotations"], repair=p["repair"],
                      detector_conf=p["detector_conf"], max_grids=p["max_grids"],
                      rotation_early_exit=p.get("rotation_early_exit", True),
                      warp_fallback=p.get("warp_fallback", True), check_ambiguity=p.get("check_ambiguity", True))
        kwargs.update(overrides)
        if cfg["models"]["source"] == "registry":
            return cls.from_registry(cfg.tracking_uri, cfg["models"]["registry_alias"], **kwargs)
        return cls(cfg.path("models", "grid_weights"), cfg.path("models", "digit_weights"), **kwargs)

    def __init__(
        self,
        grid_weights: Optional[Union[str, Path]],
        digit_weights: Optional[Union[str, Path]],
        device: str = "cpu",
        try_rotations: bool = True,
        repair: bool = True,
        localization: Optional[str] = None,
        detector_conf: float = 0.25,
        max_grids: int = 4,
        classifier=None,
        rotation_early_exit: bool = True,
        warp_fallback: bool = True,
        check_ambiguity: bool = True,
    ):
        from sudoku_cv.digit_classifier import DigitClassifier
        from sudoku_cv.grid_detector import GridDetector

        self.detector = GridDetector(grid_weights, device=device, conf=detector_conf) if grid_weights else None
        # classifier : tout objet avec predict_probs (ex. ClassicDigitReader pour la référence sans réseau)
        self.classifier = classifier if classifier is not None else DigitClassifier(digit_weights, device=device)
        self.try_rotations = try_rotations
        self.repair = repair
        self.localization = localization or ("cascade" if self.detector is not None else "opencv")
        if self.localization not in LOCALIZATIONS:
            raise ValueError(f"localization inconnue : {self.localization}")
        if self.localization != "opencv" and self.detector is None:
            raise ValueError(f"la localisation {self.localization!r} demande les poids du détecteur")
        self.max_grids = max_grids
        # Lecture à 0° déjà sûre et grille à solution unique : inutile d'essayer les 3 autres orientations
        self.rotation_early_exit = rotation_early_exit
        # Grille insoluble après le suivi des traits : 2e essai par une seule homographie sur les mêmes coins
        self.warp_fallback = warp_fallback
        # Solution trouvée mais une autre lecture plausible en donne une autre : statut "ambiguous"
        self.check_ambiguity = check_ambiguity

    def _detect(self, image: np.ndarray) -> tuple[list, float]:
        t0 = time.perf_counter()
        dets = self.detector.detect_all(image)[: self.max_grids] if self.localization != "opencv" else []
        return dets, time.perf_counter() - t0

    def run_all(self, image: np.ndarray) -> list[PipelineResult]:
        """Lit et résout chaque grille de la photo (une page de magazine en contient souvent plusieurs).

        Retourne un résultat par grille détectée, de la plus sûre à la moins sûre. Sans détection
        (ou en mode OpenCV seul), un seul résultat, cherché sur toute la photo.
        """
        t0 = time.perf_counter()
        dets, detect_time = self._detect(image)
        results = []
        for k, (bbox, conf) in enumerate(dets or [(None, 0.0)]):
            res = self._run_grid(image, bbox, conf)
            res.n_grids, res.index = len(dets), k
            res.timings["detect"] = detect_time
            results.append(res)
        total = time.perf_counter() - t0
        for res in results:
            res.timings["total"] = total
        return results

    def run(self, image: np.ndarray) -> PipelineResult:
        """Lit et résout la grille de la photo.

        S'il y a plusieurs grilles (double page de magazine), on les essaie de la plus sûre à
        la moins sûre et on garde la première résolue ; sinon le résultat de la plus sûre.
        """
        t0 = time.perf_counter()
        dets, detect_time = self._detect(image)
        results = []
        for k, (bbox, conf) in enumerate(dets or [(None, 0.0)]):  # aucune bbox : OpenCV sur toute l'image
            res = self._run_grid(image, bbox, conf)
            res.n_grids, res.index = len(dets), k
            res.timings["detect"] = detect_time
            results.append(res)
            if res.status == "solved":
                break
        rank = {"solved": 0, "ambiguous": 1, "unsolvable": 2, "complete": 3, "no_grid": 4}
        best = min(results, key=lambda r: rank[r.status])  # à égalité, la détection la plus sûre
        best.timings["total"] = time.perf_counter() - t0
        return best

    def _run_grid(self, image: np.ndarray, bbox: Optional[np.ndarray], conf: float) -> PipelineResult:
        res = PipelineResult(status="no_grid", bbox=bbox, bbox_conf=conf)
        t1 = time.perf_counter()
        cells = read_cells(image, bbox=bbox, localization=self.localization)
        t2 = time.perf_counter()
        res.timings["warp"] = t2 - t1
        if cells is None:
            return res
        res.warp = "bbox" if cells.corners is None else "dewarp"
        self._read_and_solve(res, cells, t2)
        if self.warp_fallback and res.status == "unsolvable" and cells.corners is not None:
            # Repli : suivi des traits parti de travers (traits fins d'une capture d'écran, grille
            # voisine...). Une grille plane se redresse aussi bien par une seule homographie sur les
            # mêmes 4 coins. Ce 2e essai ne coûte du temps que sur les échecs.
            t4 = time.perf_counter()
            flat, points = _homography_cells(image, cells.corners)
            alt = PipelineResult(status="no_grid", bbox=bbox, bbox_conf=conf, warp="homography")
            alt.timings["warp"] = res.timings["warp"] + time.perf_counter() - t4
            self._read_and_solve(alt, _make_cells(flat, points, cells.corners), time.perf_counter())
            for key in ("classify", "solve"):
                alt.timings[key] += res.timings[key]
            if alt.status in ("solved", "ambiguous"):
                alt.orientations_tried += res.orientations_tried
                return alt
        return res

    def _read_and_solve(self, res: PipelineResult, cells: GridCells, t2: float) -> None:
        """Lecture des 81 cases (orientation), réparation et résolution ; remplit res."""
        # Lecture dans chaque orientation, on garde la plus vraisemblable
        best = None
        for k in range(4 if self.try_rotations else 1):
            flat = np.ascontiguousarray(np.rot90(cells.flat, k))
            batch = [preprocess_cell(c) for c in split_cells(flat)] if k else cells.cells
            probs = self.classifier.predict_probs(batch)
            score = _grid_score(probs)
            if best is None or score > best[0]:
                best = (score, k, flat, probs)
            if (k == 0 and self.try_rotations and self.rotation_early_exit and score > EARLY_EXIT_SCORE
                    and count_solutions(probs.argmax(axis=1).reshape(9, 9).tolist(), max_nodes=20_000) == 1):
                break
        res.orientations_tried = k + 1
        _, res.rotation, res.flat, probs = best
        res.points = np.rot90(cells.points, res.rotation).copy()
        res.raw_grid = probs.argmax(axis=1).reshape(9, 9).tolist()
        res.confidence = probs.max(axis=1).reshape(9, 9)
        res.probs = probs
        t3 = time.perf_counter()
        res.timings["classify"] = t3 - t2

        if not (probs.argmax(axis=1) == 0).any():
            # 81 chiffres : une grille-solution imprimée (« solution du n° précédent »), pas un sudoku à résoudre
            res.status = "complete"
            res.timings["solve"] = time.perf_counter() - t3
            return
        if self.repair:
            fixed = repair_grid(probs)
            if fixed is not None:
                res.grid, res.repaired = fixed
        elif count_solutions(res.raw_grid) == 1:
            res.grid = res.raw_grid
        if res.grid is not None:
            res.solution = solve(res.grid)
        res.status = "solved" if res.solution is not None else "unsolvable"
        if res.solution is not None and self.check_ambiguity:
            res.ambiguous = ambiguous_cells(res.grid, probs)
            if res.ambiguous:
                res.status = "ambiguous"
        res.timings["solve"] = time.perf_counter() - t3


def render_solution(image: np.ndarray, res: PipelineResult, color=(40, 160, 0)) -> np.ndarray:
    """Écrit les chiffres trouvés dans les cases vides, directement sur la photo.

    Chaque chiffre est centré dans sa case (moyenne des 4 intersections de la grille), avec
    une taille proportionnelle à la case : la perspective et la courbure sont respectées.
    """
    out = image.copy()
    if res.solution is None or res.points is None:
        return out
    pts = res.points
    for r in range(9):
        for c in range(9):
            if res.grid[r][c]:
                continue
            quad = np.array([pts[r, c], pts[r, c + 1], pts[r + 1, c + 1], pts[r + 1, c]])
            cx, cy = quad.mean(axis=0)
            side = 0.5 * (np.linalg.norm(quad[0] - quad[3]) + np.linalg.norm(quad[1] - quad[2]))
            text = str(res.solution[r][c])
            scale = side / 40
            thick = max(1, int(side / 15))
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            cv2.putText(out, text, (int(cx - tw / 2), int(cy + th / 2)), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, thick, cv2.LINE_AA)
    return out


def render_solutions(image: np.ndarray, results: Sequence[PipelineResult]) -> np.ndarray:
    """`render_solution` pour chaque grille résolue de la photo."""
    out = image
    for res in results:
        out = render_solution(out, res)
    return out if out is not image else image.copy()
