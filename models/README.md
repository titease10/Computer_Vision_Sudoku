# Modèles servis

Les deux poids « champion » du Model Registry MLflow, copiés ici pour que l'API et sa CI fonctionnent
sans `mlflow.db` ni `data/` (8,7 Mo au total).

| Fichier | Modèle | Run d'entraînement | Registry | Taille | SHA-256 (début) |
|---|---|---|---|---|---|
| `grid_detector.pt` | YOLO11n detect, 1 classe (grille), run `grid_v1`, 60 époques, 640 px | `8394762a9b22400a8ce33cb771282859` (expérience `grid_detection`) | `sudoku-grid-detector` v2 (mêmes poids que v1), alias `champion` | 5,5 Mo | `24fd9989d7754ae9` |
| `digit_classifier.pt` | YOLO11n-cls, 10 classes (vide, 1-9), run `cells_v3` (= dataset de `cells_v2` + chiffres manuscrits MNIST), 64 px, 15 époques | `246d82be39724ea9b785dc8651a820a8` (expérience `digit_classification`) | `sudoku-digit-classifier` v2, alias `champion` | 3,2 Mo | `463101faffb314b1` |

Réentraîner (voir le README racine) produit de nouveaux poids dans `runs/` ; on les promeut avec
`scripts/register_models.py` puis on les recopie ici. `GET /info` sur l'API renvoie l'empreinte des
poids réellement servis.

Historique : jusqu'au 18 décembre, le classifieur servi était `cells_v2` (run `911d919e`, registry v1),
sans chiffres manuscrits. `cells_v3` le remplace : 100 % des 891 cases réelles du test (contre 99,8 %).
