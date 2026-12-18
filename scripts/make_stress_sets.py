"""Jeux de test difficiles, générés : ce que les jeux publics ne couvrent pas.

Les 41 photos de test sont toutes des grilles imprimées de journaux ou de livres. Le sujet demande aussi
les captures d'écran, les chiffres manuscrits et les photos à plusieurs grilles. En attendant assez de
photos prises par le groupe (data/group_photos), on fabrique ces cas, avec leur vérité terrain exacte :

  screenshot_light   capture d'écran d'une appli de sudoku, thème clair (chiffres saisis en bleu, ligne surlignée)
  screenshot_dark    la même en thème sombre (chiffres clairs sur fond sombre : polarité inversée)
  handwritten        grille recopiée à la main : tous les chiffres sont manuscrits (MNIST, test officiel)
  partly_solved      grille imprimée en partie remplie au stylo par un joueur (réponses justes)
  multi_synth        page de 2 à 4 grilles (synthétique)
  multi_real         deux vraies photos de test collées côte à côte
  photo_<preset>     une grille imprimée photographiée : scan, tilted, sideways, shadow, blurry, dark_noisy

Les chiffres manuscrits viennent du jeu de TEST de MNIST (jamais vus par nos modèles, qui n'ont vu que
des polices d'imprimerie). Sortie : data/stress/<jeu>/<nom>.jpg + data/stress/truth.json
(liste des grilles de chaque image, 81 chiffres, 0 = vide).

    python scripts/make_stress_sets.py --n 15 --seed 0
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sudoku_cv import generator, synth  # noqa: E402
from sudoku_cv.config import load_config  # noqa: E402

PHOTO_PRESETS = ("scan", "tilted", "sideways", "shadow", "blurry", "dark_noisy")
UI_FONTS = ("arial.ttf", "segoeui.ttf", "calibri.ttf", "verdana.ttf", "tahoma.ttf", "DejaVuSans.ttf")


def to_str(grid) -> str:
    return "".join(str(v) for row in grid for v in row)


# ---------------------------------------------------------------- chiffres manuscrits (MNIST test)
class Mnist:
    def __init__(self, root: Path):
        from torchvision.datasets import MNIST

        ds = MNIST(str(root), train=False, download=True)
        self.by_digit = {d: np.where(ds.targets.numpy() == d)[0] for d in range(1, 10)}
        self.images = ds.data.numpy()  # (10000, 28, 28), blanc sur noir

    def ink_mask(self, digit: int, rng: random.Random) -> np.ndarray:
        """Masque d'encre (0..1) d'un chiffre manuscrit tiré au hasard."""
        k = rng.choice(self.by_digit[digit])
        return self.images[k].astype(np.float32) / 255


def paste_ink(img: np.ndarray, mask: np.ndarray, box: tuple[int, int, int, int], color, rng: random.Random) -> None:
    """Dépose un masque d'encre dans la case `box` (x, y, w, h), avec taille et position un peu aléatoires."""
    x, y, w, h = box
    side = int(min(w, h) * rng.uniform(0.85, 1.15))
    m = cv2.resize(mask, (side, side), interpolation=cv2.INTER_LINEAR)
    cx = x + w // 2 + int(rng.uniform(-0.08, 0.08) * w) - side // 2
    cy = y + h // 2 + int(rng.uniform(-0.08, 0.08) * h) - side // 2
    x0, y0 = max(cx, 0), max(cy, 0)
    x1, y1 = min(cx + side, img.shape[1]), min(cy + side, img.shape[0])
    m = m[y0 - cy:y1 - cy, x0 - cx:x1 - cx, None]
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * (1 - m) + np.array(color, np.float32) * m).astype(np.uint8)


def render_mixed_grid(printed, handwritten, mnist: Mnist, rng: random.Random, pen) -> np.ndarray:
    """Grille imprimée (chiffres de `printed`) où les chiffres de `handwritten` sont écrits à la main."""
    img = synth.render_grid(printed, rng)
    cell = synth.CELL
    for r in range(9):
        for c in range(9):
            if handwritten[r][c]:
                paste_ink(img, mnist.ink_mask(handwritten[r][c], rng), (4 + c * cell, 4 + r * cell, cell, cell), pen, rng)
    return img


def page_of(grid_img: np.ndarray, rng: random.Random, title: str) -> np.ndarray:
    """Pose une grille déjà dessinée sur une page avec un titre (comme synth.render_page)."""
    gh, gw = grid_img.shape[:2]
    margin, head = 40, 80
    page = np.full((head + gh + 2 * margin, gw + 2 * margin, 3), (240, 244, 246), np.uint8)
    pil = Image.fromarray(page[..., ::-1])
    ImageDraw.Draw(pil).text((margin, 24), title, fill=synth.INK, font=synth._fonts(34, rng))
    page = np.ascontiguousarray(np.asarray(pil)[..., ::-1])
    page[head:head + gh, margin:margin + gw] = grid_img
    return page


# ---------------------------------------------------------------- captures d'écran
THEMES = {
    "light": dict(bg=(255, 255, 255), line=(190, 190, 195), bold=(40, 40, 45), given=(20, 20, 25), user=(40, 90, 220),
                  hl=(232, 240, 252), sel=(190, 215, 250), text=(60, 60, 70), key_bg=(242, 244, 248)),
    "dark": dict(bg=(18, 18, 20), line=(70, 70, 76), bold=(170, 170, 178), given=(235, 235, 240), user=(110, 170, 255),
                 hl=(34, 40, 52), sel=(45, 70, 110), text=(200, 200, 210), key_bg=(36, 36, 40)),
}


def _ui_font(size: int, rng: random.Random):
    for name in rng.sample(UI_FONTS, len(UI_FONTS)):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def render_screenshot(givens, entered, theme: str, rng: random.Random) -> np.ndarray:
    """Capture d'écran de téléphone (720 x 1480) : en-tête, grille, pavé de chiffres."""
    t = THEMES[theme]
    W, H = 720, 1480
    img = Image.new("RGB", (W, H), t["bg"])
    d = ImageDraw.Draw(img)
    d.text((40, 70), "Sudoku", fill=t["text"], font=_ui_font(48, rng))
    d.text((40, 140), f"{rng.choice(['Easy', 'Medium', 'Hard', 'Expert'])}    Mistakes: {rng.randint(0, 2)}/3    "
           f"{rng.randint(0, 19):02d}:{rng.randint(0, 59):02d}", fill=t["text"], font=_ui_font(26, rng))
    side = 648
    x0, y0 = (W - side) // 2, 230
    cell = side / 9
    sr, sc = rng.randrange(9), rng.randrange(9)  # case sélectionnée : sa ligne, sa colonne et son bloc sont surlignés
    for r in range(9):
        for c in range(9):
            box = [x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell, y0 + (r + 1) * cell]
            if (r, c) == (sr, sc):
                d.rectangle(box, fill=t["sel"])
            elif r == sr or c == sc or (r // 3, c // 3) == (sr // 3, sc // 3):
                d.rectangle(box, fill=t["hl"])
    for i in range(10):
        w = 4 if i % 3 == 0 else 1
        col = t["bold"] if i % 3 == 0 else t["line"]
        p = round(i * cell)
        d.line([(x0 + p, y0), (x0 + p, y0 + side)], fill=col, width=w)
        d.line([(x0, y0 + p), (x0 + side, y0 + p)], fill=col, width=w)
    font = _ui_font(int(cell * 0.6), rng)
    for r in range(9):
        for c in range(9):
            v, color = (givens[r][c], t["given"]) if givens[r][c] else (entered[r][c], t["user"])
            if v:
                d.text((x0 + (c + 0.5) * cell, y0 + (r + 0.5) * cell), str(v), fill=color, font=font, anchor="mm")
    # pavé de saisie sous la grille : des chiffres qui ne font pas partie de la grille
    ky = y0 + side + 120
    kw = side / 9
    for k in range(9):
        cx = x0 + (k + 0.5) * kw
        d.rounded_rectangle([cx - kw * 0.42, ky - 50, cx + kw * 0.42, ky + 50], 14, fill=t["key_bg"])
        d.text((cx, ky), str(k + 1), fill=t["user"], font=_ui_font(52, rng), anchor="mm")
    for k, label in enumerate(("Undo", "Erase", "Notes", "Hint")):
        d.text((x0 + 30 + k * 165, ky + 130), label, fill=t["text"], font=_ui_font(28, rng))
    out = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    scale = rng.choice([1.0, 0.75, 1.5])  # résolutions d'écran différentes
    out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ok, png = cv2.imencode(".png", out)
    return cv2.imdecode(png, cv2.IMREAD_COLOR)


def some_answers(puzzle, solution, rng: random.Random, frac: float):
    """Une partie des cases vides remplies avec la bonne réponse (le joueur a commencé)."""
    empty = [(r, c) for r in range(9) for c in range(9) if not puzzle[r][c]]
    chosen = set(rng.sample(empty, int(frac * len(empty))))
    return [[solution[r][c] if (r, c) in chosen else 0 for c in range(9)] for r in range(9)]


# ---------------------------------------------------------------- génération
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=15, help="images par jeu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = load_config()
    out = cfg.path("data", "stress")
    rng = random.Random(args.seed)
    mnist = Mnist(ROOT / "data/external/mnist")
    truth: dict[str, dict] = {}

    def save(set_name: str, k: int, image: np.ndarray, grids: list, **extra) -> None:
        folder = out / set_name
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{set_name}_{k:02d}"
        cv2.imwrite(str(folder / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        truth[name] = {"set": set_name, "path": f"{set_name}/{name}.jpg", "grids": [to_str(g) for g in grids], **extra}

    for k in range(args.n):
        level = rng.choice(["easy", "medium", "hard"])
        for theme in ("light", "dark"):
            puzzle, solution = generator.new_puzzle(level, rng)
            entered = some_answers(puzzle, solution, rng, rng.uniform(0, 0.4))
            # vérité : chiffres donnés + chiffres saisis (justes) ; les lire ou non ne change pas la solution
            grid = [[puzzle[r][c] or entered[r][c] for c in range(9)] for r in range(9)]
            save(f"screenshot_{theme}", k, render_screenshot(puzzle, entered, theme, rng), [grid], puzzle=to_str(puzzle))

        puzzle, solution = generator.new_puzzle(rng.choice(["easy", "medium"]), rng)
        pen = rng.choice([(140, 40, 20), (30, 30, 30), (90, 90, 95)])  # stylo bleu, noir, crayon (BGR)
        empty = [[0] * 9 for _ in range(9)]
        page = page_of(render_mixed_grid(empty, puzzle, mnist, rng, pen), rng, "SUDOKU")
        save("handwritten", k, synth.photograph(page, synth.PRESETS["easy"], rng), [puzzle])

        puzzle, solution = generator.new_puzzle(level, rng)
        answers = some_answers(puzzle, solution, rng, rng.uniform(0.2, 0.6))
        page = page_of(render_mixed_grid(puzzle, answers, mnist, rng, (150, 50, 30)), rng, "SUDOKU")
        grid = [[puzzle[r][c] or answers[r][c] for c in range(9)] for r in range(9)]
        save("partly_solved", k, synth.photograph(page, synth.PRESETS["easy"], rng), [grid], puzzle=to_str(puzzle))

        n = 2 + k % 3
        puzzles = [generator.new_puzzle(rng.choice(["easy", "medium"]), rng)[0] for _ in range(n)]
        page = synth.render_page(puzzles, rng, "SUDOKU DU JOUR")
        save("multi_synth", k, synth.photograph(page, synth.PRESETS["easy"], rng, canvas=(1100, 1100)), puzzles)

        for preset in PHOTO_PRESETS:
            puzzle, _ = generator.new_puzzle(level, rng)
            save(f"photo_{preset}", k, synth.photograph(synth.render_page([puzzle], rng), synth.PRESETS[preset], rng), [puzzle])

    # deux vraies photos de test côte à côte (jamais vues à l'entraînement)
    grid_dir = cfg.path("data", "grid_det")
    infos = json.loads((grid_dir / "corners.json").read_text(encoding="utf-8"))
    tests = sorted(n for n, i in infos.items() if i["split"] == "test")
    for k in range(args.n):
        a, b = rng.sample(tests, 2)
        if infos[a]["grid"] == infos[b]["grid"]:
            continue
        ims = [cv2.imread(str(grid_dir / "images/test" / f"{n}.jpg")) for n in (a, b)]
        h = min(i.shape[0] for i in ims)
        ims = [cv2.resize(i, (round(i.shape[1] * h / i.shape[0]), h), interpolation=cv2.INTER_AREA) for i in ims]
        image = np.hstack([ims[0], np.full((h, 20, 3), 255, np.uint8), ims[1]])
        save("multi_real", k, image, [[[int(infos[n]["grid"][9 * r + c]) for c in range(9)] for r in range(9)] for n in (a, b)],
             sources=[a, b])

    (out / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    counts = {}
    for t in truth.values():
        counts[t["set"]] = counts.get(t["set"], 0) + 1
    print(f"{len(truth)} images dans {out} : {counts}")


if __name__ == "__main__":
    main()
