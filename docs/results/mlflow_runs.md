# Runs MLflow

*Généré par `scripts/mlflow_report.py` depuis `mlflow.db`. Ne pas éditer à la main.*

Pour les voir et les comparer dans l'interface : `mlflow ui --backend-store-uri sqlite:///mlflow.db` (ou `docker compose --profile mlflow up mlflow`), puis http://127.0.0.1:5000 : sélectionner des runs d'une expérience > *Compare*.

- Model Registry : `sudoku-digit-classifier` version 2, alias `champion`, run `246d82be`
- Model Registry : `sudoku-grid-detector` version 2, alias `champion`, run `8394762a`

## digit_classification — Classifieur de cases : validation synthétique, puis cases réelles de test

4 runs terminés.

| Run | Date | metrics/accuracy_top1 | real_cell_accuracy | real_digit_accuracy | real_empty_accuracy | real_grids_perfect |
|---|---|---|---|---|---|---|
| cells_v1 | 29/10 11:39 | 99,3 % | 99,5 % | 99,3 % | 99,6 % | 3 |
| cells_v1_clean | 29/10 12:09 | 99,2 % | 99,7 % | 99,7 % | 99,7 % | 8 |
| cells_v2 | 29/10 12:30 | 99,0 % | 99,8 % | 100,0 % | 99,7 % | 10 |
| cells_v3 | 18/12 11:11 | 99,1 % | 100,0 % | 100,0 % | 100,0 % | 11 |

## grid_detection — Détecteur de grille et localisation des coins (A : OpenCV seul, B : YOLO + OpenCV, C : cadre YOLO seul)

7 runs terminés.

| Run | Date | metrics/mAP50B | test_mAP50 | test_mAP50_95 | test_A_opencv_success | test_B_yolo_opencv_success | test_C_yolo_bbox_success |
|---|---|---|---|---|---|---|---|
| opencv_baseline | 29/10 12:25 |  |  |  | 90,2 % |  |  |
| grid_v1 | 29/10 12:39 | 99,5 % | 99,5 % | 92,1 % | 90,2 % | 95,1 % | 9,8 % |
| grid_v1_eval_quadfix | 29/10 15:00 |  |  |  | 90,2 % | 95,1 % | 9,8 % |
| corners_refine | 29/10 15:11 |  |  |  | 85,4 % | 85,4 % | 9,8 % |
| corners_refine_v2 | 29/10 15:14 |  |  |  | 80,5 % | 85,4 % | 9,8 % |
| corners_refine_v3 | 29/10 15:16 |  |  |  | 90,2 % | 95,1 % | 9,8 % |
| corners_refine_v4 | 29/10 15:18 |  |  |  | 90,2 % | 95,1 % | 9,8 % |

## pipeline_eval — Pipeline de bout en bout, briques ajoutées une à une

16 runs terminés.

| Run | Date | raw_cell_accuracy | grid_correct_rate | solved_rate | wrong_solution_rate | mean_time_s |
|---|---|---|---|---|---|---|
| opencv_only | 29/10 14:42 | 94,9 % | 85,4 % | 85,4 % | 0,0 % | 0,19 s |
| yolo | 29/10 14:42 | 96,9 % | 85,4 % | 85,4 % | 0,0 % | 0,12 s |
| yolo_rot | 29/10 14:42 | 99,4 % | 92,7 % | 92,7 % | 0,0 % | 0,17 s |
| full | 29/10 14:42 | 99,4 % | 97,6 % | 97,6 % | 0,0 % | 0,16 s |
| full | 29/10 14:45 | 99,4 % | 97,6 % | 97,6 % | 0,0 % | 0,17 s |
| opencv_only | 29/10 14:59 | 94,9 % | 85,4 % | 85,4 % | 0,0 % | 0,16 s |
| yolo | 29/10 14:59 | 96,9 % | 85,4 % | 85,4 % | 0,0 % | 0,12 s |
| yolo_rot | 29/10 14:59 | 99,4 % | 92,7 % | 92,7 % | 0,0 % | 0,37 s |
| full | 29/10 14:59 | 99,4 % | 97,6 % | 97,6 % | 0,0 % | 0,45 s |
| opencv_only | 29/10 15:10 | 93,8 % | 73,2 % | 75,6 % | 0,0 % | 0,30 s |
| yolo | 29/10 15:10 | 95,8 % | 73,2 % | 75,6 % | 0,0 % | 0,34 s |
| yolo_rot | 29/10 15:11 | 98,1 % | 78,0 % | 80,5 % | 0,0 % | 0,46 s |
| full | 29/10 15:11 | 98,1 % | 87,8 % | 90,2 % | 0,0 % | 0,46 s |
| full | 29/10 15:13 | 98,2 % | 87,8 % | 90,2 % | 0,0 % | 0,47 s |
| full | 29/10 15:15 | 99,4 % | 97,6 % | 97,6 % | 0,0 % | 0,47 s |
| full | 29/10 15:17 | 99,4 % | 97,6 % | 97,6 % | 0,0 % | 0,51 s |

## approach_comparison — Comparaison des 4 approches (scripts/benchmark.py)

21 runs terminés.

| Run | Date | test/solved_rate | test/cell_accuracy | test/wrong_solution_rate | test/latency_ms_p50 | screenshot_dark/solved_rate | handwritten/solved_rate | multi_synth/solved_rate | model_size_mb |
|---|---|---|---|---|---|---|---|---|---|
| opencv_classic | 18/12 10:46 | 53,7 % | 94,9 % | 4,9 % | 419 ms | 0,0 % | 0,0 % | 0,0 % | 3,13 |
| opencv_yolocls | 18/12 10:50 | 97,6 % | 97,5 % | 0,0 % | 477 ms | 13,3 % | 0,0 % | 0,0 % | 3,21 |
| yolo_only | 18/12 10:53 | 43,9 % | 89,8 % | 2,4 % | 335 ms | 0,0 % | 0,0 % | 11,1 % | 8,72 |
| cascade | 18/12 10:59 | 97,6 % | 99,4 % | 0,0 % | 506 ms | 13,3 % | 0,0 % | 100,0 % | 8,72 |
| opencv_classic | 18/12 22:07 | 51,2 % | 94,8 % | 2,4 % | 330 ms | 0,0 % | 0,0 % | 0,0 % | 3,13 |
| opencv_yolocls | 18/12 22:09 | 95,1 % | 97,5 % | 0,0 % | 132 ms | 20,0 % | 100,0 % | 0,0 % | 3,21 |
| yolo_only | 18/12 22:12 | 36,6 % | 87,9 % | 2,4 % | 305 ms | 0,0 % | 0,0 % | 17,8 % | 8,72 |
| cascade | 18/12 22:15 | 95,1 % | 99,6 % | 0,0 % | 343 ms | 20,0 % | 93,3 % | 100,0 % | 8,72 |
| cascade_all_rotations | 18/12 22:19 | 95,1 % | 99,6 % | 0,0 % | 507 ms | 20,0 % | 93,3 % | 100,0 % | 8,72 |
| cascade_cells_v2 | 18/12 22:22 | 92,7 % | 99,1 % | 0,0 % | 343 ms | 20,0 % | 0,0 % | 100,0 % | 8,72 |
| opencv_classic | 18/12 22:42 | 53,7 % | 95,1 % | 0,0 % | 497 ms | 0,0 % | 0,0 % | 0,0 % | 3,13 |
| opencv_yolocls | 18/12 22:45 | 95,1 % | 97,5 % | 0,0 % | 302 ms | 93,3 % | 86,7 % | 0,0 % | 3,21 |
| yolo_only | 18/12 22:48 | 36,6 % | 88,3 % | 2,4 % | 303 ms | 0,0 % | 0,0 % | 15,6 % | 8,72 |
| cascade | 18/12 22:52 | 95,1 % | 99,4 % | 0,0 % | 333 ms | 93,3 % | 86,7 % | 100,0 % | 8,72 |
| cascade_all_rotations | 18/12 22:56 | 95,1 % | 99,4 % | 0,0 % | 490 ms | 93,3 % | 86,7 % | 100,0 % | 8,72 |
| cascade_cells_v2 | 18/12 23:00 | 97,6 % | 99,4 % | 0,0 % | 423 ms | 93,3 % | 0,0 % | 100,0 % | 8,72 |
| cascade_no_fallback | 18/12 23:04 | 92,7 % | 99,4 % | 0,0 % | 336 ms | 20,0 % | 86,7 % | 100,0 % | 8,72 |
| cascade_no_ambiguity | 18/12 23:08 | 97,6 % | 99,4 % | 0,0 % | 316 ms | 93,3 % | 93,3 % | 100,0 % | 8,72 |

## step_eval — Évaluation par étape

1 runs terminés.

| Run | Date | detect_mAP50 | cells_yolo_accuracy | cells_knn_accuracy | confusion_6_9 |
|---|---|---|---|---|---|
| steps | 18/12 23:09 | 99,5 % | 100,0 % | 96,6 % | 0 |

## Les comparaisons qui ont guidé les choix

| Choix | Runs comparés | Ce qu'ils ont montré |
|---|---|---|
| Ajouter des cases réelles au dataset synthétique du classifieur | `cells_v1` → `cells_v1_clean` → `cells_v2` (digit_classification) | grilles réelles lues sans erreur : 3 → 8 → 10 sur 11, à validation synthétique égale |
| Chercher les coins avec OpenCV dans le cadre YOLO | `opencv_baseline` / `grid_v1` (grid_detection) | coins justes 90,2 % (OpenCV seul) → 95,1 % (YOLO + OpenCV) ; cadre seul 9,8 % |
| Corriger le raffinement des coins | `corners_refine` → `corners_refine_v4` | 4 essais pour corriger une solution fausse sans perdre de photo de test |
| Lire dans 4 orientations, puis réparer | `opencv_only` → `yolo` → `yolo_rot` → `full` (pipeline_eval) | sudokus résolus 85,4 % → 85,4 % → 92,7 % → 97,6 %, 0 solution fausse |
| Garder la cascade plutôt que YOLO seul ou OpenCV seul | runs enfants de `benchmark-*` (approach_comparison) | voir docs/results/benchmark.md |
