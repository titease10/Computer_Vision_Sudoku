"""Résumé des runs MLflow : ce qui a été tracé et quelle comparaison a guidé chaque choix.

Lit mlflow.db et écrit docs/results/mlflow_runs.md (un tableau par expérience, et la liste des
comparaisons de runs qui ont guidé les choix). L'interface MLflow reste la référence :
    mlflow ui --backend-store-uri sqlite:///mlflow.db      ->  http://127.0.0.1:5000

    python scripts/mlflow_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sudoku_cv.config import load_config  # noqa: E402

# (expérience, métriques à montrer, libellés)
EXPERIMENTS = [
    ("digit_classification", ["metrics/accuracy_top1", "real_cell_accuracy", "real_digit_accuracy", "real_empty_accuracy",
                              "real_grids_perfect"],
     "Classifieur de cases : validation synthétique, puis cases réelles de test"),
    ("grid_detection", ["metrics/mAP50B", "test_mAP50", "test_mAP50_95", "test_A_opencv_success", "test_B_yolo_opencv_success",
                        "test_C_yolo_bbox_success"],
     "Détecteur de grille et localisation des coins (A : OpenCV seul, B : YOLO + OpenCV, C : cadre YOLO seul)"),
    ("pipeline_eval", ["raw_cell_accuracy", "grid_correct_rate", "solved_rate", "wrong_solution_rate", "mean_time_s"],
     "Pipeline de bout en bout, briques ajoutées une à une"),
    ("approach_comparison", ["test/solved_rate", "test/cell_accuracy", "test/wrong_solution_rate", "test/latency_ms_p50",
                             "screenshot_dark/solved_rate", "handwritten/solved_rate", "multi_synth/solved_rate", "model_size_mb"],
     "Comparaison des 4 approches (scripts/benchmark.py)"),
    ("step_eval", ["detect_mAP50", "cells_yolo_accuracy", "cells_knn_accuracy", "confusion_6_9"], "Évaluation par étape"),
    ("api_latency", ["seq_client_p50_ms", "seq_client_p95_ms", "par_throughput_rps", "seq_error_rate"], "Latence de l'API"),
]


RATE_HINTS = ("accuracy", "rate", "success", "map", "precision", "recall")
TIME_HINTS = ("time_s", "_s_", "seconds")
MS_HINTS = ("_ms", "latency")


def fmt(v, key: str = "") -> str:
    """Formate une métrique selon son nom : taux en %, temps en s ou ms, compte en entier."""
    if v is None or v != v:
        return ""
    k = key.lower()
    if any(h in k for h in MS_HINTS):
        return f"{v:.0f} ms"
    if any(h in k for h in TIME_HINTS) or k.endswith("_s"):
        return f"{v:.2f} s".replace(".", ",")
    if any(h in k for h in RATE_HINTS) and abs(v) <= 1:
        return f"{100 * v:.1f} %".replace(".", ",")
    if float(v).is_integer():
        return f"{v:.0f}"
    return f"{v:.2f}".replace(".", ",")


def main() -> None:
    import mlflow

    cfg = load_config()
    mlflow.set_tracking_uri(cfg.tracking_uri)
    client = mlflow.MlflowClient()
    L = ["# Runs MLflow\n", "*Généré par `scripts/mlflow_report.py` depuis `mlflow.db`. Ne pas éditer à la main.*\n",
         "Pour les voir et les comparer dans l'interface : `mlflow ui --backend-store-uri sqlite:///mlflow.db` "
         "(ou `docker compose --profile mlflow up mlflow`), puis http://127.0.0.1:5000 : sélectionner des runs "
         "d'une expérience > *Compare*.\n"]
    for m in client.search_registered_models():
        for alias, version in (m.aliases or {}).items():
            v = client.get_model_version(m.name, version)
            L.append(f"- Model Registry : `{m.name}` version {version}, alias `{alias}`, run `{v.run_id[:8]}`")
    L.append("")
    for name, metrics, title in EXPERIMENTS:
        exp = client.get_experiment_by_name(name)
        if exp is None:
            continue
        runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"])
        runs = [r for r in runs if r.info.status == "FINISHED"]
        if not runs:
            continue
        shown = [k for k in metrics if any(k in r.data.metrics for r in runs)]
        L += [f"## {name} — {title}\n", f"{len(runs)} runs terminés.\n",
              "| Run | Date | " + " | ".join(shown) + " |", "|---|---|" + "---|" * len(shown)]
        for r in runs:
            if not any(k in r.data.metrics for k in shown):
                continue  # run parent sans métrique propre
            date = r.info.start_time and __import__("datetime").datetime.fromtimestamp(r.info.start_time / 1000).strftime("%d/%m %H:%M")
            L.append(f"| {r.info.run_name} | {date} | " + " | ".join(fmt(r.data.metrics.get(k), k) for k in shown) + " |")
        L.append("")
    L += ["## Les comparaisons qui ont guidé les choix\n",
          "| Choix | Runs comparés | Ce qu'ils ont montré |", "|---|---|---|",
          "| Ajouter des cases réelles au dataset synthétique du classifieur | `cells_v1` → `cells_v1_clean` → `cells_v2` (digit_classification) | grilles réelles lues sans erreur : 3 → 8 → 10 sur 11, à validation synthétique égale |",
          "| Chercher les coins avec OpenCV dans le cadre YOLO | `opencv_baseline` / `grid_v1` (grid_detection) | coins justes 90,2 % (OpenCV seul) → 95,1 % (YOLO + OpenCV) ; cadre seul 9,8 % |",
          "| Corriger le raffinement des coins | `corners_refine` → `corners_refine_v4` | 4 essais pour corriger une solution fausse sans perdre de photo de test |",
          "| Lire dans 4 orientations, puis réparer | `opencv_only` → `yolo` → `yolo_rot` → `full` (pipeline_eval) | sudokus résolus 85,4 % → 85,4 % → 92,7 % → 97,6 %, 0 solution fausse |",
          "| Garder la cascade plutôt que YOLO seul ou OpenCV seul | runs enfants de `benchmark-*` (approach_comparison) | voir docs/results/benchmark.md |", ""]
    out = ROOT / "docs/results/mlflow_runs.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
