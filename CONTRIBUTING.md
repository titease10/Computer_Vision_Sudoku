# Contribuer

## Qui fait quoi

| Domaine | Responsable | Fichiers |
|---|---|---|
| Données, modèles, MLflow | Vincent | `scripts/build_*`, `scripts/train_*`, `scripts/register_models.py`, `scripts/dataset_manifest.py`, `labels/` |
| Pipeline, API, évaluation, tests | Titien | `src/sudoku_cv/`, `api/`, `scripts/evaluate.py`, `scripts/benchmark.py`, `tests/` |
| Application, photos réelles, documentation | Aymeric | `app/`, `data/group_photos` + `labels/group_photos.json`, `docs/`, `presentation/` |

## Règles

- **Chacun commite sous son nom.** Avant le premier commit sur une machine :
  `git config user.name "Prénom Nom"` et `git config user.email "adresse@exemple.fr"`.
  Les contributions de chaque membre se lisent ensuite avec `git shortlog -sn`.
- Une branche par sujet (`feat/api-latence`, `fix/repair-timeout`, `data/photos-groupe`), puis une
  pull request relue par un autre membre avant la fusion dans `main`.
- Messages de commit en français, au présent, qui disent ce qui change et pourquoi.
- `python -m pytest` et `python scripts/check_split.py` passent avant chaque pull request (la CI les relance).
- Pas de données, de poids d'entraînement ni de `mlflow.db` dans git (voir `.gitignore`). Seuls les poids
  servis (`models/`) et le manifeste du dataset (`labels/dataset_manifest.json`) sont versionnés.
- Toute valeur réglable va dans `config/config.yaml`, pas dans le code.
- Un nouveau résultat chiffré vient d'un script qui le régénère (`docs/results/` est généré, pas édité à la main).

## Ajouter des photos du groupe

1. Copier les photos dans `data/group_photos/`.
2. `python scripts/label_photos.py` : pré-remplit `labels/group_photos.json` avec la lecture du pipeline.
3. Corriger les 81 chiffres de chaque grille, remplir `type` et `author`, passer `checked` à `true`.
4. `python scripts/benchmark.py --datasets test group`.
