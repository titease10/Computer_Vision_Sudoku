"""Dataset cells_v3 : cells_v2 + des cases manuscrites, pour lire aussi les chiffres écrits à la main.

Le classifieur cells_v2 n'a vu que des polices d'imprimerie : sur une grille recopiée à la main, il lit
~94 % des cases mais aucun sudoku n'est résolu (benchmark). On ajoute des chiffres manuscrits du jeu
d'ENTRAÎNEMENT de MNIST (le jeu difficile `handwritten` utilise le jeu de TEST de MNIST : aucune fuite).

Pour que ces cases ressemblent à de vraies cases, elles passent par le pipeline : page dessinée
(chiffres imprimés et manuscrits mêlés, stylo bleu, noir ou crayon), photographiée (synth.photograph),
puis redressée par read_cells et découpée. Une page n'est gardée que si cells_v2 relit ses cases
imprimées et vides à 98 % au moins : sinon le redressement est décalé et les étiquettes seraient fausses.

Le test (cases réelles des photos rg1990) est celui de cells_v2, inchangé, pour comparer les runs.

    python scripts/build_handwritten_cells.py --pages 220
    python scripts/train_cells.py --data data/cells_cls_v3 --epochs 15 --name cells_v3
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from make_stress_sets import paste_ink, page_of  # noqa: E402
from sudoku_cv import generator, synth  # noqa: E402
from sudoku_cv.config import load_config  # noqa: E402
from sudoku_cv.digit_classifier import DigitClassifier  # noqa: E402
from sudoku_cv.pipeline import read_cells  # noqa: E402

PENS = [(140, 40, 20), (30, 30, 30), (90, 90, 95), (40, 40, 150)]  # bleu, noir, crayon, rouge (BGR)


class MnistTrain:
    def __init__(self, root: Path):
        from torchvision.datasets import MNIST

        ds = MNIST(str(root), train=True, download=True)
        self.images = ds.data.numpy()
        self.by_digit = {d: np.where(ds.targets.numpy() == d)[0] for d in range(1, 10)}

    def ink_mask(self, digit: int, rng: random.Random) -> np.ndarray:
        return self.images[rng.choice(self.by_digit[digit])].astype(np.float32) / 255


def make_page(mnist: MnistTrain, rng: random.Random):
    """Page avec une grille : chaque chiffre est imprimé ou manuscrit. Retourne (photo, vérité, masque manuscrit)."""
    puzzle, solution = generator.new_puzzle(rng.choice(["easy", "medium"]), rng)
    style = rng.choice(["all_hand", "answers", "mixed"])
    hand = np.zeros((9, 9), bool)
    shown = np.array(puzzle)
    if style == "all_hand":  # grille recopiée à la main
        hand = shown > 0
    elif style == "answers":  # grille imprimée, réponses du joueur au stylo
        empty = np.argwhere(shown == 0)
        pick = empty[rng.sample(range(len(empty)), int(rng.uniform(0.3, 0.8) * len(empty)))]
        for r, c in pick:
            shown[r, c] = solution[r][c]
            hand[r, c] = True
    else:  # moitié-moitié
        hand = (shown > 0) & (np.array([[rng.random() < 0.5 for _ in range(9)] for _ in range(9)]))
    printed = np.where(hand, 0, shown).tolist()
    img = synth.render_grid(printed, rng)
    pen = rng.choice(PENS)
    cell = synth.CELL
    for r, c in np.argwhere(hand):
        paste_ink(img, mnist.ink_mask(int(shown[r, c]), rng), (4 + c * cell, 4 + r * cell, cell, cell), pen, rng)
    page = page_of(img, rng, "SUDOKU")
    shot = synth.PRESETS[rng.choice(["scan", "easy", "easy", "tilted", "shadow"])]
    return synth.photograph(page, shot, rng), shown, hand


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=ROOT / "data/cells_cls_v2")
    parser.add_argument("--out", type=Path, default=ROOT / "data/cells_cls_v3")
    parser.add_argument("--pages", type=int, default=220)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    shutil.copytree(args.src, args.out, ignore=shutil.ignore_patterns("*.cache"))
    cfg = load_config()
    checker = DigitClassifier(cfg.path("models", "digit_weights"))
    mnist = MnistTrain(ROOT / "data/external/mnist")
    rng = random.Random(args.seed)
    added = {"train": [0] * 10, "val": [0] * 10}
    kept = rejected = 0
    for k in range(args.pages):
        image, truth, hand = make_page(mnist, rng)
        cells = read_cells(image)
        if cells is None:
            rejected += 1
            continue
        pred = checker.predict_probs(cells.cells).argmax(1).reshape(9, 9)
        check = ~hand  # cases imprimées et vides : cells_v2 les lit bien si la grille est bien découpée
        if (pred[check] == truth[check]).mean() < 0.98:
            rejected += 1
            continue
        kept += 1
        split = "val" if k < args.val_fraction * args.pages else "train"
        for r, c in np.argwhere(hand):  # seules les cases manuscrites sont ajoutées
            d = int(truth[r, c])
            cv2.imwrite(str(args.out / split / str(d) / f"hw_{k:04d}_{r}{c}.png"), cells.cells[9 * r + c])
            added[split][d] += 1
    stats = json.loads((args.out / "stats.json").read_text(encoding="utf-8"))
    stats["recipe"]["handwritten_mnist_train"] = {"pages": args.pages, "kept": kept, "rejected": rejected,
                                                  "added": added, "seed": args.seed}
    for split in ("train", "val"):
        stats["counts"][split] = [a + b for a, b in zip(stats["counts"][split], added[split])]
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(f"pages gardées {kept}, rejetées {rejected} ; cases manuscrites ajoutées : {added}")


if __name__ == "__main__":
    main()
