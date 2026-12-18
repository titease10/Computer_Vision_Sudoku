# 12. Suivi MLflow et reproductibilité

## Ce qui est tracé

Tout passe par une base MLflow locale (`mlflow.db`, adresse dans `config/config.yaml`).
Le résumé de tous les runs, généré depuis la base, est dans [results/mlflow_runs.md](results/mlflow_runs.md).

| Expérience | Script | Paramètres | Métriques | Artefacts |
|---|---|---|---|---|
| `digit_classification` | `train_cells.py` | modèle, époques, batch, taille d'image, effectifs du dataset, nombre de polices | courbes Ultralytics (perte, top-1), puis sur les cases réelles de test : cases, chiffres, vides justes, grilles parfaites | `stats.json` du dataset, matrice de confusion, liste des erreurs, poids |
| `grid_detection` | `train_grid.py` | modèle, époques, taille d'image | courbes (mAP50, mAP50-95, précision, rappel), mAP sur le test, taux de coins justes des 3 méthodes (A/B/C) | évaluation des coins par photo, poids |
| `pipeline_eval` | `evaluate.py` | briques actives (détecteur, orientations, réparation), poids utilisés | grilles trouvées, cases justes, sudokus résolus, solutions fausses, temps | résultat par photo (JSON) |
| `approach_comparison` | `benchmark.py` | approche, localisation, lecteur, **empreinte du dataset** | par jeu : résolus, cases, chiffres, vides, solutions fausses, latence p50/p95, temps par étape ; taille des modèles | lignes par image, matrice de confusion, tableau final |
| `step_eval` | `eval_steps.py` | — | mAP de détection, précision des lecteurs, confusions 6↔9 | rapport, matrices de confusion |
| `api_latency` | `load_test_api.py` | URL, nombre de requêtes, parallélisme | latence client p50/p95, temps serveur, débit, erreurs | rapport |

Le benchmark crée un run parent (`benchmark-<date>`) et un run enfant par approche : dans l'interface,
on déplie le parent, on coche les 4 enfants et *Compare* affiche les métriques côte à côte.

Les deux modèles retenus sont dans le **Model Registry** avec l'alias `champion`
(`sudoku-grid-detector` ← `grid_v1`, `sudoku-digit-classifier` ← `cells_v3` depuis le 18 décembre, `cells_v2` avant). L'application et l'API peuvent les charger par
l'alias (`SUDOKU_MODELS_SOURCE=registry`) ou depuis `models/` (copie des mêmes poids, pour le
conteneur et la CI).

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db           # http://127.0.0.1:5000
docker compose --profile mlflow up mlflow                   # la même chose, dans Docker
python scripts/mlflow_report.py                             # régénère results/mlflow_runs.md
```

**Pour la présentation** : ouvrir `approach_comparison`, déplier le dernier `benchmark-*`, comparer
les 4 enfants (graphique « Parallel coordinates » sur `test/solved_rate` et `test/latency_ms_p50`),
puis montrer dans `pipeline_eval` les 4 runs `opencv_only` → `full` et dans `digit_classification`
`cells_v1` → `cells_v2`, qui ont décidé de l'architecture.

## Version des données

Les images ne sont pas dans git (jeux publics sous leurs propres licences, plusieurs centaines de Mo).
`labels/dataset_manifest.json`, lui, est versionné : empreinte SHA-256 de chaque photo, son split, sa
source, l'identifiant de sa grille, et l'empreinte globale du dataset de cases. Son `digest`
(`967b7fbeaaad` aujourd'hui) est enregistré dans chaque run du benchmark.

```bash
python scripts/dataset_manifest.py --check   # mes données sont-elles celles du manifeste ?
python scripts/check_split.py                # aucune grille de test vue à l'entraînement ?
```

`check_split.py` vérifie que chacune des 91 grilles n'est que dans un split (le piège des mêmes pages
photographiées sous plusieurs angles), qu'aucun fichier n'est dupliqué entre splits, et que les cases
d'entraînement du classifieur ne viennent d'aucune photo de test. Il tourne aussi sans `data/`, sur
le manifeste seul (`--labels-only`), donc en CI.

Les jeux difficiles (`data/stress`) sont regénérés à l'identique par
`make_stress_sets.py --seed 0` : ils n'ont pas besoin d'être versionnés.

## Reproduire de zéro

Toutes les commandes partent de la racine du dépôt, avec l'environnement activé. Temps indiqués sur
un portable (CPU 20 threads, sans GPU).

```bash
# 0. environnement
python -m venv .venv && source .venv/Scripts/activate        # Linux/Mac : .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 1. données publiques (non versionnées)
git clone https://github.com/rg1990/cv-sudoku-solver data/external/cv-sudoku-solver
git clone https://github.com/wichtounet/sudoku_dataset data/external/wichtounet
python scripts/build_grid_dataset.py                                   # data/grid_det, découpage par grille
python scripts/build_cells_dataset.py --out data/cells_cls_v2 --real-digits --oblique
python scripts/build_handwritten_cells.py --pages 220                # data/cells_cls_v3 = v2 + manuscrit (MNIST train)
python scripts/dataset_manifest.py --check                             # doit afficher « identiques »
python scripts/check_split.py

# 2. entraînement (facultatif : les poids sont dans models/)
python scripts/train_grid.py --epochs 60 --name grid_v1                # ~30 min sur CPU
python scripts/train_cells.py --data data/cells_cls_v3 --epochs 15 --name cells_v3   # ~30 min
python scripts/register_models.py                                      # alias champion (grid_v1, cells_v3)

# 3. évaluation
python scripts/evaluate.py                                             # 4 configurations, pipeline_eval
python scripts/make_stress_sets.py --n 15 --seed 0                     # jeux difficiles
python scripts/benchmark.py                                            # ~1 h, docs/results/benchmark.md
python scripts/eval_steps.py && python scripts/gradcam.py
python -m pytest

# 4. service
uvicorn api.main:app --port 8000                                       # ou docker compose up --build
SUDOKU_API_URL=http://localhost:8000 streamlit run app/streamlit_app.py
python scripts/load_test_api.py --url http://localhost:8000
```

Sans réentraîner (étape 2 sautée), on retrouve exactement les chiffres du test : les poids de
`models/` sont ceux des runs `grid_v1` et `cells_v3`. Un réentraînement redonne des chiffres très
proches mais pas identiques au bit près : l'entraînement Ultralytics sur CPU fixe sa graine
(`seed=0`, `deterministic=True` par défaut) mais certaines opérations PyTorch restent non déterministes.
