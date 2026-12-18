"""Pré-étiquetage des photos prises par le groupe, à vérifier ensuite à la main.

1. Déposer les photos dans data/group_photos/ (JPEG ou PNG), une ou plusieurs grilles par photo.
2. python scripts/label_photos.py
   -> ajoute chaque nouvelle photo à labels/group_photos.json avec la lecture du pipeline comme brouillon,
      et écrit data/group_photos/_preview/<photo>.jpg (grille lue numérotée par grille) pour la vérification.
3. Pour chaque photo, dans labels/group_photos.json :
     - corriger les 81 chiffres de chaque grille (ligne par ligne, 0 = case vide) en regardant la photo ;
     - mettre "type" : journal, livre, manuscrit, ecran (photo d'écran), capture (capture d'écran), multi... ;
     - passer "checked" à true. Seules les photos vérifiées comptent dans l'évaluation.
4. python scripts/benchmark.py --datasets test group   (ou le benchmark complet)

Une grille qu'on ne veut pas compter (coupée par le bord, illisible même pour un humain) : la retirer de "grids".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sudoku_cv.config import load_config  # noqa: E402
from sudoku_cv.pipeline import SudokuPipeline  # noqa: E402

LABELS = ROOT / "labels/group_photos.json"
DOC = ["Photos prises par le groupe : 81 chiffres par grille, ligne par ligne, 0 = vide.",
       "Remplie par scripts/label_photos.py (lecture du pipeline), puis corrigée et vérifiée à la main (checked: true).",
       "type : journal, livre, manuscrit, ecran, capture, multi. author : qui a pris la photo."]


def preview(image: np.ndarray, results) -> np.ndarray:
    out = image.copy()
    for k, r in enumerate(results):
        if r.points is None:
            continue
        p = r.points
        quad = np.array([p[0, 0], p[0, 9], p[9, 9], p[9, 0]], np.int32)
        cv2.polylines(out, [quad], True, (0, 140, 255), max(2, image.shape[1] // 400))
        cv2.putText(out, f"grille {k}", tuple(quad[0] + [5, -10]), cv2.FONT_HERSHEY_SIMPLEX,
                    image.shape[1] / 900, (0, 140, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    cfg = load_config()
    folder = cfg.path("data", "group_photos")
    folder.mkdir(parents=True, exist_ok=True)
    labels = json.loads(LABELS.read_text(encoding="utf-8")) if LABELS.exists() else {"_doc": DOC}
    photos = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.name not in labels]
    if not photos:
        print(f"Aucune nouvelle photo dans {folder}")
        return
    pipe = SudokuPipeline.from_config(cfg)
    (folder / "_preview").mkdir(exist_ok=True)
    for p in photos:
        image = cv2.imread(str(p))
        if image is None:
            print(f"[illisible] {p.name}")
            continue
        results = [r for r in pipe.run_all(image) if r.grid or r.raw_grid]
        grids = ["".join(map(str, np.asarray(r.grid or r.raw_grid).ravel())) for r in results]
        labels[p.name] = {"type": "", "author": "", "checked": False, "grids": grids,
                          "pipeline_status": [r.status for r in results]}
        cv2.imwrite(str(folder / "_preview" / f"{p.stem}.jpg"), preview(image, results))
        print(f"{p.name}: {len(grids)} grille(s) lue(s), statut {[r.status for r in results]}")
    LABELS.write_text(json.dumps(labels, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n-> {LABELS} : vérifier les chiffres, remplir type/author, puis checked: true")


if __name__ == "__main__":
    main()
