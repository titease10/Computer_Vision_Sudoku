"""Vérifie qu'aucune grille du test n'a été vue à l'entraînement.

Le piège des jeux publics : la même page photographiée sous plusieurs angles. Un découpage par photo
mettrait la même grille en train et en test, et le score de test serait gonflé. On vérifie donc :

  1. chaque grille (identifiée par ses 81 chiffres) n'apparaît que dans un seul split (détecteur) ;
  2. aucun fichier image identique dans deux splits ;
  3. les cases du test du classifieur ne viennent que de photos du test, et aucune case d'entraînement
     ne vient d'une photo (ou d'une grille) du test ;
  4. les photos de test du classifieur et celles du détecteur sont les mêmes grilles.

    python scripts/check_split.py                 # avec data/ (vérifications 1 à 4)
    python scripts/check_split.py --labels-only   # sans data/, sur labels/dataset_manifest.json (CI)

Code de sortie 1 si une vérification échoue.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sudoku_cv.config import load_config  # noqa: E402

MANIFEST = ROOT / "labels" / "dataset_manifest.json"


def check_manifest(manifest: dict) -> list[str]:
    errors = []
    photos = manifest["grid_det"]["photos"]
    splits_of_grid, splits_of_file = defaultdict(set), defaultdict(set)
    for name, p in photos.items():
        splits_of_grid[p["grid_id"]].add(p["split"])
        splits_of_file[p["sha256"]].add(p["split"])
    leaks = {g: s for g, s in splits_of_grid.items() if len(s) > 1}
    dups = {f: s for f, s in splits_of_file.items() if len(s) > 1}
    print(f"[1] {len(splits_of_grid)} grilles distinctes, {len(leaks)} présentes dans plusieurs splits")
    print(f"[2] {len(photos)} photos, {len(dups)} fichiers identiques dans plusieurs splits")
    errors += [f"grille {g} dans {sorted(s)}" for g, s in leaks.items()]
    errors += [f"fichier {f} dans {sorted(s)}" for f, s in dups.items()]

    # rg1990 : photos de test du classifieur (labels) == photos rg de test du détecteur
    labels = json.loads((ROOT / "labels/rg1990_grids.json").read_text(encoding="utf-8"))
    cls_test = {Path(n).stem for n in labels["test"]}
    det_test = {n.removeprefix("rg_") for n, p in photos.items() if p["source"] == "rg1990" and p["split"] == "test"}
    det_train = {n.removeprefix("rg_") for n, p in photos.items() if p["source"] == "rg1990" and p["split"] != "test"}
    cls_train = {Path(n).stem for n in labels["train"]}
    print(f"[4] rg1990 : test classifieur {sorted(cls_test, key=int)} / test détecteur {sorted(det_test, key=int)}")
    if cls_test & det_train:
        errors.append(f"photos de test du classifieur dans le train du détecteur : {sorted(cls_test & det_train)}")
    if cls_train & det_test:
        errors.append(f"photos d'entraînement du classifieur dans le test du détecteur : {sorted(cls_train & det_test)}")
    return errors


def check_cells(cells_dir: Path, test_photos: set[str]) -> list[str]:
    """Les noms des cases réelles portent la photo d'origine : 18_02.png (test), real_10_25_0.png (train)."""
    errors = []
    test_src = {re.match(r"(\d+)_\d+", p.name).group(1) for p in (cells_dir / "test").rglob("*.png")}
    train_src = {m.group(1) for split in ("train", "val") for p in (cells_dir / split).rglob("real_*.png")
                 if (m := re.match(r"real_(\d+)_", p.name))}
    print(f"[3] cases de test issues des photos {sorted(test_src, key=int)} ; "
          f"cases réelles d'entraînement issues de {len(train_src)} photos, dont {len(train_src & test_photos)} du test")
    if not test_src <= test_photos:
        errors.append(f"cases de test issues de photos hors test : {sorted(test_src - test_photos)}")
    if train_src & test_photos:
        errors.append(f"cases d'entraînement issues de photos de test : {sorted(train_src & test_photos)}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels-only", action="store_true", help="n'utilise que le manifeste committé (pas data/)")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    errors = check_manifest(manifest)
    if not args.labels_only:
        labels = json.loads((ROOT / "labels/rg1990_grids.json").read_text(encoding="utf-8"))
        errors += check_cells(load_config().path("data", "cells"), {Path(n).stem for n in labels["test"]})
    for e in errors:
        print("ÉCHEC :", e)
    print("OK : découpage par grille respecté" if not errors else f"{len(errors)} problème(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
