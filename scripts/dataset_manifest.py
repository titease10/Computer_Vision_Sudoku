"""Version du dataset : empreinte de chaque fichier, découpage, grille de chaque photo.

Les images ne sont pas dans git (licences des jeux publics, taille), mais ce manifeste l'est : il fige
le contenu exact de chaque version. Deux personnes qui ont le même manifeste ont les mêmes données, et
scripts/check_split.py s'en sert pour vérifier le découpage, y compris en CI sans les images.

    python scripts/dataset_manifest.py              # écrit labels/dataset_manifest.json
    python scripts/dataset_manifest.py --check      # compare data/ au manifeste committé (code 1 si différent)

La version (`digest`) est aussi enregistrée dans chaque run MLflow d'évaluation (paramètre dataset_digest).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sudoku_cv.config import load_config  # noqa: E402

OUT = ROOT / "labels" / "dataset_manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grid_id(grid: str) -> str:
    """Identifiant d'une grille : deux photos de la même page ont le même."""
    return hashlib.sha1(grid.encode()).hexdigest()[:12]


def folder_digest(folder: Path) -> tuple[str, dict]:
    """Empreinte globale d'un dataset de classification (dossiers split/classe/*.png) + effectifs."""
    h = hashlib.sha256()
    counts: dict[str, dict[str, int]] = {}
    for p in sorted(folder.rglob("*.png")):
        rel = p.relative_to(folder).as_posix()
        h.update(rel.encode() + sha256(p).encode())
        split, cls = rel.split("/")[:2]
        counts.setdefault(split, Counter())[cls] += 1
    return h.hexdigest()[:16], {s: dict(sorted(c.items(), key=lambda kv: int(kv[0]))) for s, c in counts.items()}


def build() -> dict:
    cfg = load_config()
    grid_dir = cfg.path("data", "grid_det")
    infos = json.loads((grid_dir / "corners.json").read_text(encoding="utf-8"))
    photos = {}
    for name, info in sorted(infos.items()):
        img = grid_dir / "images" / info["split"] / f"{name}.jpg"
        photos[name] = {"split": info["split"], "source": info["source"], "grid_id": grid_id(info["grid"]),
                        "sha256": sha256(img)[:16]}
    cells_digest, cells_counts = folder_digest(cfg.path("data", "cells"))
    manifest = {
        "_doc": "Généré par scripts/dataset_manifest.py. Ne pas éditer à la main.",
        "grid_det": {
            "counts": dict(Counter(p["split"] for p in photos.values())),
            "distinct_grids": dict(Counter(s for s, _ in {(p["split"], p["grid_id"]) for p in photos.values()})),
            "sources": dict(Counter(p["source"] for p in photos.values())),
            "photos": photos,
        },
        "cells": {"digest": cells_digest, "counts": cells_counts},
    }
    h = hashlib.sha256(json.dumps(photos, sort_keys=True).encode() + cells_digest.encode())
    manifest["digest"] = h.hexdigest()[:12]
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="vérifie que data/ correspond au manifeste committé")
    args = parser.parse_args()
    manifest = build()
    if args.check:
        ref = json.loads(OUT.read_text(encoding="utf-8"))
        same = ref["digest"] == manifest["digest"]
        print(f"manifeste {ref['digest']} / données {manifest['digest']} : {'identiques' if same else 'DIFFÉRENTS'}")
        sys.exit(0 if same else 1)
    OUT.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    g = manifest["grid_det"]
    print(f"version {manifest['digest']} : photos {g['counts']}, grilles distinctes {g['distinct_grids']}, "
          f"cases {manifest['cells']['digest']}")


if __name__ == "__main__":
    main()
