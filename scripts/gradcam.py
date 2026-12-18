"""Explicabilité du classifieur de chiffres (YOLO11n-cls) : Grad-CAM et carte d'occlusion.

Pour une case, on montre où le modèle regarde pour décider :
  - Grad-CAM (couche 4, carte 8x8 pour une entrée 64x64) : gradient de la classe prédite par rapport aux
    activations, moyenné par canal, puis somme pondérée des activations (ReLU) ;
  - occlusion : on masque un carré de 16 px qui glisse sur la case et on mesure la baisse de probabilité
    de la classe prédite. Plus lent mais sans hypothèse sur le réseau.

Figures (docs/img/) :
  gradcam_digits.png   un exemple juste par classe (vide, 1 à 9)
  gradcam_errors.png   les cases mal lues du test, et des chiffres manuscrits (MNIST) mal lus
  gradcam_6_9.png      un 6 et le même tourné de 180° : seul le contexte de la grille les sépare

    python scripts/gradcam.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sudoku_cv.cells import preprocess_cell  # noqa: E402
from sudoku_cv.config import load_config  # noqa: E402
from sudoku_cv.digit_classifier import DigitClassifier  # noqa: E402

LAYER = 4
NAMES = ["vide"] + [str(d) for d in range(1, 10)]


class GradCAM:
    def __init__(self, weights: Path):
        from ultralytics import YOLO

        self.yolo = YOLO(str(weights), task="classify")
        self.net = self.yolo.model.float().eval()
        for p in self.net.parameters():
            p.requires_grad_(True)
        self.to_digit = {i: int(n) for i, n in self.net.names.items()}
        self.from_digit = {d: i for i, d in self.to_digit.items()}
        self._acts = {}
        layer = self.net.model[LAYER]
        layer.register_forward_hook(lambda m, i, o: self._acts.__setitem__("a", o))
        layer.register_full_backward_hook(lambda m, gi, go: self._acts.__setitem__("g", go[0]))

    @staticmethod
    def tensor(cell_bgr: np.ndarray) -> torch.Tensor:
        """Même prétraitement qu'Ultralytics pour la classification : RGB, [0, 1], 64x64."""
        rgb = cv2.cvtColor(cv2.resize(cell_bgr, (64, 64)), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255

    def probs(self, cells: list[np.ndarray]) -> np.ndarray:
        with torch.no_grad():
            out = self.net(torch.cat([self.tensor(c) for c in cells]))
        p = (out[0] if isinstance(out, (tuple, list)) else out).numpy()
        res = np.zeros_like(p)
        for i, d in self.to_digit.items():
            res[:, d] = p[:, i]
        return res

    def cam(self, cell: np.ndarray, digit: int) -> np.ndarray:
        x = self.tensor(cell).requires_grad_(True)
        out = self.net(x)
        logits = out[1] if isinstance(out, (tuple, list)) else out
        self.net.zero_grad()
        logits[0, self.from_digit[digit]].backward()
        a, g = self._acts["a"][0], self._acts["g"][0]
        w = g.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((w * a).sum(0)).detach().numpy()
        cam = cv2.resize(cam, (64, 64), interpolation=cv2.INTER_CUBIC)
        return cam / (cam.max() + 1e-8)

    def occlusion(self, cell: np.ndarray, digit: int, patch: int = 16, stride: int = 4) -> np.ndarray:
        base = self.probs([cell])[0, digit]
        cell = cv2.resize(cell, (64, 64))
        fill = int(np.median(cell))
        heat, count = np.zeros((64, 64), np.float32), np.zeros((64, 64), np.float32)
        variants, boxes = [], []
        for y in range(0, 64 - patch + 1, stride):
            for x in range(0, 64 - patch + 1, stride):
                v = cell.copy()
                v[y:y + patch, x:x + patch] = fill
                variants.append(v)
                boxes.append((y, x))
        p = np.concatenate([self.probs(variants[k:k + 64])[:, digit] for k in range(0, len(variants), 64)])
        for (y, x), pk in zip(boxes, p):
            heat[y:y + patch, x:x + patch] += max(0.0, base - pk)
            count[y:y + patch, x:x + patch] += 1
        heat /= np.maximum(count, 1)
        return heat / (heat.max() + 1e-8)


def overlay(cell: np.ndarray, heat: np.ndarray) -> np.ndarray:
    cell = cv2.resize(cell, (64, 64))
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(cell, 0.5, color, 0.5, 0)


def figure(gc: GradCAM, cells: list[np.ndarray], captions: list[str], path: Path) -> None:
    """3 lignes : case, Grad-CAM, occlusion ; légende sous chaque colonne."""
    cols = []
    probs = gc.probs(cells)
    for cell, cap, p in zip(cells, captions, probs):
        d = int(p.argmax())
        col = np.vstack([cv2.resize(cv2.resize(cell, (64, 64)), (128, 128), interpolation=cv2.INTER_NEAREST),
                         cv2.resize(overlay(cell, gc.cam(cell, d)), (128, 128)),
                         cv2.resize(overlay(cell, gc.occlusion(cell, d)), (128, 128))])
        col = cv2.copyMakeBorder(col, 0, 44, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(col, cap, (6, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(col, f"lu {NAMES[d]} ({p[d]:.2f})", (6, 422), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (30, 30, 180), 1, cv2.LINE_AA)
        cols.append(col)
    left = np.full((cols[0].shape[0], 92, 3), 255, np.uint8)
    for k, label in enumerate(("case", "Grad-CAM", "occlusion")):
        cv2.putText(left, label, (4, 70 + 128 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.hstack([left] + cols))


def main() -> None:
    cfg = load_config()
    weights = cfg.path("models", "digit_weights")
    gc = GradCAM(weights)
    out = ROOT / "docs/img"
    test = cfg.path("data", "cells") / "test"

    # contrôle : mêmes probabilités que le classifieur utilisé par le pipeline
    sample = [cv2.imread(str(p)) for p in sorted((test / "5").glob("*.png"))[:4]]
    ref = DigitClassifier(weights).predict_probs(sample)
    assert np.allclose(ref, gc.probs(sample), atol=2e-2), "prétraitement différent de celui d'Ultralytics"

    cells, caps = [], []
    for c in range(10):
        files = sorted((test / str(c)).glob("*.png"))
        if files:
            cells.append(cv2.imread(str(files[len(files) // 2])))
            caps.append(f"vrai {NAMES[c]}")
    figure(gc, cells, caps, out / "gradcam_digits.png")

    # erreurs : cases de test mal lues + chiffres manuscrits mal lus
    errs, ecaps = [], []
    for c in range(10):
        for p in sorted((test / str(c)).glob("*.png")):
            cell = cv2.imread(str(p))
            if int(gc.probs([cell])[0].argmax()) != c:
                errs.append(cell)
                ecaps.append(f"vrai {NAMES[c]} (test)")
    try:
        from torchvision.datasets import MNIST

        ds = MNIST(str(ROOT / "data/external/mnist"), train=False, download=True)
        rng = np.random.default_rng(1)
        hw = []
        for k in rng.permutation(len(ds))[:400]:
            d = int(ds.targets[k])
            if d == 0:
                continue
            ink = ds.data[k].numpy().astype(np.float32) / 255
            ink = cv2.copyMakeBorder(cv2.resize(ink, (40, 40)), 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=0)
            cell = preprocess_cell(cv2.cvtColor((255 * (1 - 0.85 * ink)).astype(np.uint8), cv2.COLOR_GRAY2BGR))
            if int(gc.probs([cell])[0].argmax()) != d:
                hw.append((cell, f"vrai {d} (manuscrit)"))
        for cell, cap in hw[: max(0, 10 - len(errs))]:
            errs.append(cell)
            ecaps.append(cap)
        print(f"MNIST : {len(hw)} erreurs sur ~360 chiffres manuscrits")
    except Exception as exc:  # pas de MNIST hors ligne : on garde les erreurs du test
        print("MNIST indisponible :", exc)
    if errs:
        figure(gc, errs[:10], ecaps[:10], out / "gradcam_errors.png")

    six = cv2.imread(str(sorted((test / "6").glob("*.png"))[0]))
    nine = cv2.imread(str(sorted((test / "9").glob("*.png"))[0]))
    figure(gc, [six, cv2.rotate(six, cv2.ROTATE_180), nine, cv2.rotate(nine, cv2.ROTATE_180)],
           ["vrai 6", "6 tourné 180°", "vrai 9", "9 tourné 180°"], out / "gradcam_6_9.png")
    print("figures :", [p.name for p in out.glob("gradcam_*.png")])


if __name__ == "__main__":
    main()
