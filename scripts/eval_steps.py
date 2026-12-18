"""Évaluation étape par étape : où le pipeline se trompe-t-il ?

  1. Détection de la grille (YOLO11n) : précision, rappel, mAP sur les 41 photos de test ;
     rappel par type de photo sur les jeux difficiles (lu dans les lignes du benchmark).
  2. Localisation (coins) : taux de coins à moins de 3 % du côté, par approche (benchmark).
  3. Lecture des cases, isolée : les 891 cases des photos de test rg1990, redressées avec le pipeline,
     lues par YOLO11n-cls et par HOG + k-NN. Précision et rappel par classe, matrice de confusion
     (dont 6/9 et 1/7), galerie des erreurs.
  4. Lecture des cases dans le pipeline complet, par type de photo (matrice par jeu, benchmark).

Prérequis : scripts/benchmark.py lancé (lit runs/benchmark/rows_*.json).
Sorties : docs/results/steps.md, docs/img/confusion_*.png, docs/img/cells_errors_final.png,
expérience MLflow step_eval.

    python scripts/eval_steps.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sudoku_cv.classic_reader import ClassicDigitReader  # noqa: E402
from sudoku_cv.config import load_config  # noqa: E402
from sudoku_cv.digit_classifier import DigitClassifier  # noqa: E402
from sudoku_cv.evaluation import confusion  # noqa: E402

IMG = ROOT / "docs/img"
OUT = ROOT / "docs/results"
CLASS_NAMES = ["vide"] + [str(d) for d in range(1, 10)]


def pct(v) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.1f} %".replace(".", ",")


def plot_confusion(m: np.ndarray, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = m / np.maximum(m.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=130)
    ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if m[i, j]:
                ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.6 else ("#B42318" if i != j else "black"))
    ax.set_xticks(range(10), CLASS_NAMES)
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set_xlabel("lu par le modèle")
    ax.set_ylabel("vérité")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def per_class(m: np.ndarray) -> list[tuple[str, int, float, float]]:
    rows = []
    for c in range(10):
        tp, support, predicted = m[c, c], m[c].sum(), m[:, c].sum()
        rows.append((CLASS_NAMES[c], int(support), tp / predicted if predicted else float("nan"),
                     tp / support if support else float("nan")))
    return rows


def isolated_cells(cells_dir: Path) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    X, y, names = [], [], []
    for c in range(10):
        for p in sorted((cells_dir / "test" / str(c)).glob("*.png")):
            X.append(cv2.imread(str(p)))
            y.append(c)
            names.append(p.name)
    return X, np.array(y), names


def error_gallery(X, y, pred, conf, path: Path, max_n: int = 24) -> int:
    idx = [i for i in np.argsort(-conf) if pred[i] != y[i]][:max_n]
    if not idx:
        return 0
    tiles = []
    for i in idx:
        t = cv2.resize(X[i], (96, 96), interpolation=cv2.INTER_NEAREST)
        t = cv2.copyMakeBorder(t, 0, 26, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(t, f"{CLASS_NAMES[y[i]]}>{CLASS_NAMES[pred[i]]} {conf[i]:.2f}", (2, 116),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 30, 180), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(t, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    while len(tiles) % 8:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[k:k + 8]) for k in range(0, len(tiles), 8)]
    cv2.imwrite(str(path), np.vstack(rows))
    return len(idx)


def detection_metrics(cfg) -> dict:
    from ultralytics import YOLO

    res = YOLO(str(cfg.path("models", "grid_weights"))).val(data=str(cfg.path("data", "grid_det") / "data.yaml"),
                                                            split="test", imgsz=640, device="cpu", verbose=False,
                                                            plots=False, project=str(ROOT / "runs/eval"),
                                                            name="detect_test", exist_ok=True)
    return {"precision": float(res.box.mp), "recall": float(res.box.mr), "mAP50": float(res.box.map50),
            "mAP50_95": float(res.box.map)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    IMG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, float] = {}
    L = ["# Évaluation étape par étape\n", "*Généré par `scripts/eval_steps.py`. Ne pas éditer à la main.*\n"]

    # 1. détection
    det = detection_metrics(cfg)
    metrics.update({f"detect_{k}": v for k, v in det.items()})
    L += ["## 1. Détection de la grille (YOLO11n), 41 photos de test\n",
          "| Précision | Rappel | mAP50 | mAP50-95 |", "|---|---|---|---|",
          f"| {pct(det['precision'])} | {pct(det['recall'])} | {det['mAP50']:.3f} | {det['mAP50_95']:.3f} |".replace(".", ","), ""]

    rows_path = {n: ROOT / "runs/benchmark" / f"rows_{n}.json" for n in ("cascade", "yolo_only", "opencv_yolocls", "opencv_classic")}
    rows = {n: json.loads(p.read_text(encoding="utf-8")) for n, p in rows_path.items() if p.exists()}
    if "cascade" in rows:
        L += ["Grille trouvée (au moins autant de grilles lues que de grilles présentes), pipeline retenu :\n",
              "| Jeu | Images | Grilles présentes | Grilles trouvées |", "|---|---|---|---|"]
        for d in dict.fromkeys(r["dataset"] for r in rows["cascade"]):
            sub = [r for r in rows["cascade"] if r["dataset"] == d]
            n = sum(r["n_grids_true"] for r in sub)
            found = sum(min(r["n_grids_found"], r["n_grids_true"]) for r in sub)
            L.append(f"| {d} | {len(sub)} | {n} | {pct(found / n)} |")
        L.append("")

    # 2. coins
    if rows:
        L += ["## 2. Localisation des coins, 41 photos de test\n",
              "Une photo est réussie si ses 4 coins sont à moins de 3 % du côté de la grille.\n",
              "| Approche | Coins à < 3 % | Erreur médiane |", "|---|---|---|"]
        for n, rs in rows.items():
            errs = [r["corner_error"] for r in rs if r["dataset"] == "test" and r["corner_error"] is not None]
            if errs:
                L.append(f"| {n} | {pct(np.mean([e < 0.03 for e in errs]))} | {pct(float(np.median(errs)))} |")
                metrics[f"corner_ok_{n}"] = float(np.mean([e < 0.03 for e in errs]))
        L.append("")

    # 3. lecture des cases isolées
    X, y, names = isolated_cells(cfg.path("data", "cells"))
    yolo = DigitClassifier(cfg.path("models", "digit_weights")).predict_probs(X)
    knn_path = ROOT / "runs/classic/knn.npz"
    knn = (ClassicDigitReader.load(knn_path) if knn_path.exists()
           else ClassicDigitReader().fit_folder(cfg.path("data", "cells") / "train")).predict_probs(X)
    L += [f"## 3. Lecture des cases seule ({len(y)} cases des 11 photos de test rg1990)\n",
          "| Lecteur | Toutes les cases | Chiffres | Cases vides |", "|---|---|---|---|"]
    for label, probs in (("YOLO11n-cls", yolo), ("HOG + k-NN (OpenCV)", knn)):
        p = probs.argmax(1)
        acc, dig, emp = (p == y).mean(), (p[y > 0] == y[y > 0]).mean(), (p[y == 0] == 0).mean()
        L.append(f"| {label} | {pct(acc)} | {pct(dig)} | {pct(emp)} |")
        key = "yolo" if label.startswith("YOLO") else "knn"
        metrics.update({f"cells_{key}_accuracy": float(acc), f"cells_{key}_digit_acc": float(dig), f"cells_{key}_empty_acc": float(emp)})
    m_yolo = np.zeros((10, 10), int)
    np.add.at(m_yolo, (y, yolo.argmax(1)), 1)
    m_knn = np.zeros((10, 10), int)
    np.add.at(m_knn, (y, knn.argmax(1)), 1)
    plot_confusion(m_yolo, "YOLO11n-cls, cases de test isolées", IMG / "confusion_cells_yolo.png")
    plot_confusion(m_knn, "HOG + k-NN, cases de test isolées", IMG / "confusion_cells_knn.png")
    n_err = error_gallery(X, y, yolo.argmax(1), yolo.max(1), IMG / "cells_errors_final.png")
    L += ["", "Par classe (YOLO11n-cls) :\n", "| Classe | Cases | Précision | Rappel |", "|---|---|---|---|"]
    L += [f"| {c} | {n} | {pct(p)} | {pct(r)} |" for c, n, p, r in per_class(m_yolo)]
    L += ["", "![Matrice de confusion YOLO11n-cls](../img/confusion_cells_yolo.png) "
          "![Matrice de confusion HOG + k-NN](../img/confusion_cells_knn.png)", "",
          f"{n_err} case(s) mal lue(s) par YOLO11n-cls, de la plus sûre à la moins sûre "
          "(vérité > lu, confiance) :\n" if n_err else "Aucune case mal lue par YOLO11n-cls.\n",
          "![Erreurs](../img/cells_errors_final.png)\n" if n_err else ""]
    six_nine = int(m_yolo[6, 9] + m_yolo[9, 6])
    one_seven = int(m_yolo[1, 7] + m_yolo[7, 1])
    L += [f"Confusions 6↔9 : {six_nine} ; 1↔7 : {one_seven} (YOLO11n-cls, cases isolées). "
          "Le 6 et le 9 ne se distinguent que par l'orientation : la lecture dans les 4 orientations les sépare "
          "grâce aux autres chiffres de la grille (voir le Grad-CAM, doc 11).\n"]
    metrics["confusion_6_9"] = six_nine

    # 4. dans le pipeline complet, par type de photo
    if "cascade" in rows:
        L += ["## 4. Lecture des cases dans le pipeline retenu, par type de photo\n",
              "| Jeu | Cases justes | Chiffres justes | Vides justes | 6↔9 | 1↔7 | vide lu chiffre | chiffre lu vide |",
              "|---|---|---|---|---|---|---|---|"]
        for d in dict.fromkeys(r["dataset"] for r in rows["cascade"]):
            sub = [r for r in rows["cascade"] if r["dataset"] == d]
            m = confusion(sub)
            tot = m.sum()
            if not tot:
                continue
            dig = m[1:, 1:].trace() / max(1, m[1:].sum())
            L.append(f"| {d} | {pct(m.trace() / tot)} | {pct(dig)} | {pct(m[0, 0] / max(1, m[0].sum()))} | "
                     f"{m[6, 9] + m[9, 6]} | {m[1, 7] + m[7, 1]} | {m[0, 1:].sum()} | {m[1:, 0].sum()} |")
            if d in ("test", "handwritten", "screenshot_dark", "partly_solved"):
                plot_confusion(m, f"Pipeline retenu, jeu {d}", IMG / f"confusion_pipeline_{d}.png")
        L += ["", "![test](../img/confusion_pipeline_test.png) ![manuscrit](../img/confusion_pipeline_handwritten.png)", ""]

    (OUT / "steps.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    if not args.no_mlflow:
        import mlflow

        mlflow.set_tracking_uri(cfg.tracking_uri)
        mlflow.set_experiment("step_eval")
        with mlflow.start_run(run_name="steps"):
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(OUT / "steps.md"))
            for p in IMG.glob("confusion_*.png"):
                mlflow.log_artifact(str(p), "figures")
    print("\n".join(L))


if __name__ == "__main__":
    main()
