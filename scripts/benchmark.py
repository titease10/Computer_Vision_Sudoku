"""Comparaison chiffrée des approches : performance, temps d'inférence, taille, robustesse par type de photo.

Quatre approches, avec le même post-traitement (4 orientations + réparation par les règles) pour que
l'écart vienne uniquement de la vision :

  opencv_classic  OpenCV seul : coins par contours + suivi des traits, chiffres par HOG + k-NN (aucun réseau)
  opencv_yolocls  coins OpenCV sur toute la photo, chiffres par YOLO11n-cls
  yolo_only       YOLO seul : cadre YOLO11n redressé tel quel (homographie), chiffres par YOLO11n-cls
  cascade         retenue : cadre YOLO11n -> coins OpenCV dans le cadre -> suivi des traits -> YOLO11n-cls

Jeux :
  test        41 vraies photos jamais vues (30 wichtounet + 11 rg1990), coins vrais connus
  perturbed   les mêmes avec flou, bruit, sous-exposition, basse résolution, JPEG q15, à l'envers
  stress      jeux générés (scripts/make_stress_sets.py) : captures d'écran, manuscrit, plusieurs grilles...
  group       photos du groupe (data/group_photos + labels/group_photos.json), si présentes

Sorties : docs/results/benchmark.{json,md}, runs/benchmark/rows_<approche>.json, et un run MLflow parent
(expérience approach_comparison) avec un run enfant par approche.

    python scripts/benchmark.py                          # tout (~30 min sur CPU)
    python scripts/benchmark.py --datasets test --limit 5 --no-mlflow   # essai rapide
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sudoku_cv.classic_reader import ClassicDigitReader  # noqa: E402
from sudoku_cv.config import load_config  # noqa: E402
from sudoku_cv.evaluation import (confusion, evaluate_sample, group_photos, perturbed, stress_sets,  # noqa: E402
                                  summarize, test_photos)
from sudoku_cv.pipeline import SudokuPipeline  # noqa: E402

APPROACHES = {
    "opencv_classic": dict(localization="opencv", reader="hog_knn", label="OpenCV seul (HOG + k-NN)"),
    "opencv_yolocls": dict(localization="opencv", reader="yolo11n-cls", label="OpenCV + YOLO-cls"),
    "yolo_only": dict(localization="bbox", reader="yolo11n-cls", label="YOLO seul (cadre + YOLO-cls)"),
    "cascade": dict(localization="cascade", reader="yolo11n-cls", label="Cascade YOLO → OpenCV → YOLO-cls"),
    # variantes de contrôle de la cascade retenue (hors comparaison principale, voir --approaches)
    "cascade_all_rotations": dict(localization="cascade", reader="yolo11n-cls", early_exit=False,
                                  label="Cascade, 4 orientations toujours lues"),
    "cascade_cells_v2": dict(localization="cascade", reader="yolo11n-cls", digit_weights="runs/cells/cells_v2/weights/best.pt",
                             label="Cascade, classifieur cells_v2 (sans manuscrit)"),
    "cascade_no_fallback": dict(localization="cascade", reader="yolo11n-cls", warp_fallback=False,
                                label="Cascade, sans repli par homographie"),
    "cascade_no_ambiguity": dict(localization="cascade", reader="yolo11n-cls", check_ambiguity=False,
                                 label="Cascade, sans contrôle d'ambiguïté"),
}
MAIN = ["opencv_classic", "opencv_yolocls", "yolo_only", "cascade"]
DATASET_LABELS = {
    "test": "Photos réelles de test", "test_blur": "réelles + flou", "test_noise": "réelles + bruit",
    "test_dark": "réelles sous-exposées", "test_lowres": "réelles en basse résolution (320 px)",
    "test_jpeg_q15": "réelles + JPEG très compressé", "test_rot180": "réelles à l'envers",
    "photo_scan": "Page imprimée : scan", "photo_tilted": "Page imprimée : de biais", "photo_sideways": "Page imprimée : à 90°",
    "photo_shadow": "Page imprimée : ombre forte", "photo_blurry": "Page imprimée : floue",
    "photo_dark_noisy": "Page imprimée : sombre et bruitée",
    "screenshot_light": "Capture d'écran, thème clair", "screenshot_dark": "Capture d'écran, thème sombre",
    "handwritten": "Grille entièrement manuscrite", "partly_solved": "Imprimée + réponses au stylo",
    "multi_synth": "2 à 4 grilles par page (synth.)", "multi_real": "2 vraies photos côte à côte", "group": "Photos du groupe",
}
KNN_PATH = ROOT / "runs/classic/knn.npz"


def params_count(weights: Path) -> int:
    from ultralytics import YOLO

    return int(sum(p.numel() for p in YOLO(str(weights)).model.parameters()))


def build(name: str, cfg) -> tuple[SudokuPipeline, dict]:
    a = APPROACHES[name]
    grid_w, digit_w = cfg.path("models", "grid_weights"), cfg.path("models", "digit_weights")
    if a.get("digit_weights"):
        digit_w = ROOT / a["digit_weights"]
    files, classifier = [], None
    if a["reader"] == "hog_knn":
        if not KNN_PATH.exists():
            ClassicDigitReader().fit_folder(cfg.path("data", "cells") / "train").save(KNN_PATH)
        classifier = ClassicDigitReader.load(KNN_PATH)
        files.append(KNN_PATH)
    else:
        files.append(digit_w)
    if a["localization"] != "opencv":
        files.append(grid_w)
    pipe = SudokuPipeline(grid_w if a["localization"] != "opencv" else None, digit_w if classifier is None else None,
                          localization=a["localization"], classifier=classifier, try_rotations=True, repair=True,
                          rotation_early_exit=a.get("early_exit", True), warp_fallback=a.get("warp_fallback", True),
                          check_ambiguity=a.get("check_ambiguity", True))
    size = {"model_size_mb": sum(f.stat().st_size for f in files) / 1e6,
            "n_params": sum(params_count(f) for f in files if f.suffix == ".pt") if files else 0,
            "n_neural_nets": sum(f.suffix == ".pt" for f in files)}
    return pipe, size


def run_approach(name: str, cfg, datasets: dict[str, list]) -> tuple[dict, dict, list[dict]]:
    pipe, size = build(name, cfg)
    first = next(s for samples in datasets.values() for s in samples)
    pipe.run(first.load())  # échauffement : les premiers appels PyTorch sont plus lents
    rows = []
    for group, samples in datasets.items():
        t0 = time.perf_counter()
        for s in samples:
            rows.append(evaluate_sample(pipe, s))
        print(f"  {name:15s} {group:10s} {len(samples):4d} images  {time.perf_counter() - t0:6.1f} s", flush=True)
    by_dataset = {}
    for d in dict.fromkeys(r["dataset"] for r in rows):
        by_dataset[d] = summarize([r for r in rows if r["dataset"] == d])
    for cat in ("wichtounet", "rg1990"):
        sub = [r for r in rows if r["dataset"] == "test" and r["category"] == cat]
        if sub:
            by_dataset[f"test:{cat}"] = summarize(sub)
    return size, by_dataset, rows


def pct(v) -> str:
    return "—" if v is None else f"{100 * v:.1f} %".replace(".", ",")


def ms(v) -> str:
    return "—" if v is None else f"{v:.0f} ms"


def markdown(results: dict, meta: dict) -> str:
    names = [n for n in MAIN if n in results]
    controls = [n for n in results if n not in MAIN]
    L = [f"# Comparaison des approches\n", f"*Généré par `scripts/benchmark.py` le {meta['date']} — {meta['machine']}. "
         f"Dataset {meta['dataset_digest']}. Ne pas éditer à la main.*\n"]
    t = {n: results[n]["datasets"].get("test", {}) for n in names}
    L += ["## Sur les 41 photos réelles de test\n",
          "| Approche | Réseaux | Taille des modèles | Paramètres | Coins à < 3 % | Cases justes | Sudokus résolus | Signalés ambigus | Solutions fausses | Latence p50 | Latence p95 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        s, m = results[n]["size"], t[n]
        size_mb = f"{s['model_size_mb']:.1f} Mo".replace(".", ",")
        n_params = f"{s['n_params'] / 1e6:.2f} M".replace(".", ",")
        L.append(f"| {APPROACHES[n]['label']} | {s['n_neural_nets']} | {size_mb} | {n_params} | "
                 f"{pct(m.get('corner_ok_rate'))} | {pct(m.get('cell_accuracy'))} | "
                 f"{pct(m.get('solved_rate'))} | {pct(m.get('ambiguous_rate'))} | {pct(m.get('wrong_solution_rate'))} | "
                 f"{ms(m.get('latency_ms_p50'))} | "
                 f"{ms(m.get('latency_ms_p95'))} |")
    L += ["", "Le modèle k-NN n'a pas de paramètres appris : sa « taille » est celle des exemples mémorisés.", "",
          "## Temps moyen par étape (photos réelles de test, CPU)\n",
          "| Approche | Détection YOLO | Coins + redressement | Lecture des 81 cases (×4 orientations) | Réparation + résolution | Total moyen |",
          "|---|---|---|---|---|---|"]
    for n in names:
        m = t[n]
        L.append(f"| {APPROACHES[n]['label']} | {ms(m.get('step_ms_detect'))} | {ms(m.get('step_ms_warp'))} | "
                 f"{ms(m.get('step_ms_classify'))} | {ms(m.get('step_ms_solve'))} | {ms(m.get('latency_ms_mean'))} |")
    datasets = [d for d in DATASET_LABELS if any(d in results[n]["datasets"] for n in names)]
    for metric, title in (("solved_rate", "Sudokus résolus"), ("cell_accuracy", "Cases lues correctement"),
                          ("ambiguous_rate", "Signalés ambigus (solution montrée, à vérifier)"),
                          ("wrong_solution_rate", "Solutions fausses")):
        L += ["", f"## Robustesse par type de photo : {title.lower()}\n",
              "| Jeu | Images | " + " | ".join(APPROACHES[n]["label"] for n in names) + " |",
              "|---|---|" + "---|" * len(names)]
        for d in datasets:
            first = next(results[n]["datasets"][d] for n in names if d in results[n]["datasets"])
            L.append(f"| {DATASET_LABELS[d]} | {first['n_images']} | "
                     + " | ".join(pct(results[n]["datasets"].get(d, {}).get(metric)) for n in names) + " |")
    if controls and "cascade" in results:
        variants = ["cascade"] + controls
        L += ["", "## Variantes de la cascade retenue\n",
              "Mêmes images ; seule change la ligne indiquée. Latences sur les 41 photos réelles de test.\n",
              "| Variante | Résolus (test) | Lecture des cases (moyenne) | Latence moyenne | p50 | p95 | Manuscrit | Stylo | Écran sombre | Ambigus (toutes images) | Solutions fausses (toutes images) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in variants:
            d = results[n]["datasets"]
            t = d.get("test", {})
            allw = [m["wrong_solution_rate"] * m["n_grids"] for k, m in d.items() if ":" not in k]
            ngr = sum(m["n_grids"] for k, m in d.items() if ":" not in k)
            alla = [m.get("ambiguous_rate", 0) * m["n_grids"] for k, m in d.items() if ":" not in k]
            L.append(f"| {APPROACHES[n]['label']} | {pct(t.get('solved_rate'))} | {ms(t.get('step_ms_classify'))} | "
                     f"{ms(t.get('latency_ms_mean'))} | {ms(t.get('latency_ms_p50'))} | {ms(t.get('latency_ms_p95'))} | "
                     f"{pct(d.get('handwritten', {}).get('solved_rate'))} | {pct(d.get('partly_solved', {}).get('solved_rate'))} | "
                     f"{pct(d.get('screenshot_dark', {}).get('solved_rate'))} | {pct(sum(alla) / ngr if ngr else None)} | "
                     f"{pct(sum(allw) / ngr if ngr else None)} |")
    return "\n".join(L) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--approaches", nargs="+", default=list(APPROACHES), choices=list(APPROACHES),
                        help="par défaut les 4 approches et les 2 variantes de contrôle de la cascade")
    parser.add_argument("--datasets", nargs="+", default=["test", "perturbed", "stress", "group"],
                        choices=["test", "perturbed", "stress", "group"])
    parser.add_argument("--limit", type=int, default=0, help="n images max par jeu (essai rapide)")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/results")
    args = parser.parse_args()

    cfg = load_config()
    base = test_photos(cfg.path("data", "grid_det"))
    datasets = {"test": base}
    if "perturbed" in args.datasets:
        datasets["perturbed"] = perturbed(base)
    if "stress" in args.datasets:
        datasets["stress"] = stress_sets(cfg.path("data", "stress"))
    if "group" in args.datasets:
        datasets["group"] = group_photos(cfg.path("data", "group_photos"), ROOT / "labels/group_photos.json")
    datasets = {k: v for k, v in datasets.items() if k in args.datasets and v}
    if args.limit:
        datasets = {k: [s for d in dict.fromkeys(x.dataset for x in v) for s in [x for x in v if x.dataset == d][: args.limit]]
                    for k, v in datasets.items()}
    manifest = json.loads((ROOT / "labels/dataset_manifest.json").read_text(encoding="utf-8"))
    import torch

    meta = {"date": time.strftime("%Y-%m-%d"), "machine": f"{platform.processor() or platform.machine()}, "
            f"{torch.get_num_threads()} threads PyTorch, CPU", "dataset_digest": manifest["digest"],
            "n_images": {k: len(v) for k, v in datasets.items()}}
    print("jeux :", meta["n_images"])

    results, all_rows = {}, {}
    mlflow = None
    if not args.no_mlflow:
        import mlflow

        mlflow.set_tracking_uri(cfg.tracking_uri)
        mlflow.set_experiment("approach_comparison")
        parent = mlflow.start_run(run_name=f"benchmark-{meta['date']}")
        mlflow.log_params({"datasets": ",".join(datasets), "dataset_digest": manifest["digest"], "limit": args.limit})
    for name in args.approaches:
        size, by_dataset, rows = run_approach(name, cfg, datasets)
        results[name] = {"size": size, "datasets": by_dataset}
        all_rows[name] = rows
        out_rows = ROOT / "runs/benchmark" / f"rows_{name}.json"
        out_rows.parent.mkdir(parents=True, exist_ok=True)
        out_rows.write_text(json.dumps(rows), encoding="utf-8")
        if mlflow:
            with mlflow.start_run(run_name=name, nested=True):
                a = APPROACHES[name]
                mlflow.log_params({"approach": name, "localization": a["localization"], "reader": a["reader"],
                                   "try_rotations": True, "repair": True, "rotation_early_exit": a.get("early_exit", True),
                                   "digit_weights": a.get("digit_weights", "models/digit_classifier.pt"),
                                   "dataset_digest": manifest["digest"]})
                mlflow.log_metrics({k: float(v) for k, v in size.items()})
                for d, m in by_dataset.items():
                    mlflow.log_metrics({f"{d.replace(':', '_')}/{k}": float(v) for k, v in m.items()})
                np.savetxt(out_rows.with_suffix(".confusion.csv"), confusion([r for r in rows if r["dataset"] == "test"]),
                           fmt="%d", delimiter=",")
                mlflow.log_artifact(str(out_rows))
                mlflow.log_artifact(str(out_rows.with_suffix(".confusion.csv")))
        t = by_dataset.get("test", {})
        print(f"== {name}: résolus {pct(t.get('solved_rate'))}, cases {pct(t.get('cell_accuracy'))}, "
              f"fausses {pct(t.get('wrong_solution_rate'))}, p50 {ms(t.get('latency_ms_p50'))}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark.json").write_text(json.dumps({"meta": meta, "results": results}, indent=1), encoding="utf-8")
    (args.out / "benchmark.md").write_text(markdown(results, meta), encoding="utf-8")
    if mlflow:
        mlflow.log_artifact(str(args.out / "benchmark.md"))
        mlflow.log_artifact(str(args.out / "benchmark.json"))
        mlflow.end_run()
    print(f"\n-> {args.out / 'benchmark.md'}")


if __name__ == "__main__":
    main()
