# 10. API REST, conteneurs et déploiement

Le modèle est servi par une API REST (FastAPI), empaquetée dans une image Docker autonome.
L'application Streamlit ne charge plus les modèles elle-même quand `SUDOKU_API_URL` est défini :
elle envoie la photo à l'API et affiche la réponse.

```
navigateur ──> application Streamlit (8501) ──HTTP──> API FastAPI (8000) ──> pipeline (YOLO, OpenCV, YOLO-cls, solveur)
```

## Les routes

| Route | Entrée | Sortie |
|---|---|---|
| `GET /health` | — | `{"status": "ok", "models_loaded": true}` ; `degraded` si les poids n'ont pas pu être chargés |
| `GET /info` | — | version, source des modèles, taille et empreinte SHA-256 des poids, réglages du pipeline |
| `POST /v1/solve` | photo en multipart (champ `image`) | statut, nombre de grilles, et pour chaque grille : lecture brute, confiance par case, cases réparées, solution, coins, temps par étape |
| `POST /v1/classify` | `{"images": [base64...]}` | chiffre lu et confiance de chaque case (sert au jeu de l'application) |

Options de `/v1/solve` : `all_grids` (toutes les grilles de la photo, défaut oui), `render` (photo annotée
en JPEG base64), `include_flat` (grille redressée), `rotations` et `repair` (remplacent la config pour
cette requête). La documentation interactive (Swagger) est sur `/docs`.

```bash
curl -F "image=@docs/img/user_grille_rose.jpg" "http://localhost:8000/v1/solve?render=true"
```

Extrait de réponse :

```json
{
  "status": "solved", "n_grids": 1, "n_solved": 1, "image_size": [446, 481], "inference_ms": 402.3,
  "grids": [{
    "index": 0, "status": "solved", "bbox": [12.4, 70.1, 433.0, 470.2], "bbox_conf": 0.93, "rotation": 0,
    "raw_grid": [[4, 6, 0, 2, 0, 0, 0, 0, 0], "..."], "solution": [[4, 6, 9, 2, 7, 5, 1, 3, 8], "..."],
    "confidence": [[0.999, 0.998, "..."]], "repaired": [],
    "timings_ms": {"detect": 61.0, "warp": 120.4, "classify": 180.2, "solve": 12.9, "total": 402.3}
  }]
}
```

## Gestion des erreurs

| Cas | Code | Exemple de réponse |
|---|---|---|
| Fichier absent | 422 | validation FastAPI |
| Format non géré (PDF, texte...) | 415 | `format non géré : application/pdf (JPEG ou PNG attendu)` |
| Fichier vide ou image illisible | 400 | `image illisible` |
| Fichier trop gros (> `api.max_upload_mb`) | 413 | `fichier trop gros (max 10 Mo)` |
| Modèles pas chargés | 503 | `modèles non chargés : ...` |
| Erreur imprévue | 500 | `{"detail": "erreur interne", "request_id": "..."}` (la trace reste dans les logs) |
| Aucune grille / grille illisible | 200 | `status: "no_grid"` ou `"unsolvable"` : ce n'est pas une erreur du service |

Une grille illisible n'est jamais « résolue au hasard » : la réponse dit `unsolvable` et l'application
affiche qu'elle ne peut pas conclure. Les très grandes photos sont réduites à 2000 px de côté avant
traitement ; les coordonnées renvoyées sont remises à l'échelle de la photo envoyée.

Chaque réponse porte `X-Request-ID` (repris du client s'il en envoie un) et `X-Process-Time-ms`, et
chaque requête est journalisée (`méthode chemin code durée [id]`). Le client Python
(`src/sudoku_cv/remote.py`) refait la requête en cas d'erreur réseau ou de 5xx (service qui redémarre,
réveil d'un service cloud endormi), avec une attente croissante.

Tests : `tests/test_api.py` (photo à deux grilles, photo sans grille, fichiers invalides, trop gros,
classification, aller-retour du client). Ils tournent sans serveur grâce au `TestClient` de FastAPI.

## Conteneurs

| Image | Fichier | Contenu |
|---|---|---|
| `snap-sudoku-api` | `Dockerfile.api` | Python 3.11 slim, PyTorch CPU, dépendances minimales (`requirements-api.txt`), code, config et poids. Utilisateur non root, `HEALTHCHECK` sur `/health`, port fixé par `PORT` |
| `snap-sudoku-app` | `Dockerfile` | l'application, les scripts et les tests |

```bash
docker compose up --build                           # API :8000 + application :8501 (qui passe par l'API)
docker compose --profile mlflow up mlflow           # interface MLflow :5000 sur mlflow.db
docker compose --profile test run --rm tests        # tests unitaires dans le conteneur
docker build -f Dockerfile.api -t snap-sudoku-api . && docker run -p 8000:8000 snap-sudoku-api
```

Les poids sont dans le dépôt (`models/`, 8,7 Mo) : l'image de l'API n'a besoin ni de `data/` ni de
MLflow, ce qui la rend déployable telle quelle. Leur provenance est dans [models/README.md](../models/README.md).

## Déploiement cloud

Cible retenue : **Hugging Face Spaces** (Docker), gratuit, 2 vCPU et 16 Go de RAM, ce qui suffit pour
PyTorch CPU et nos deux modèles nano. Render est décrit en alternative (`deploy/render.yaml`), mais son
offre gratuite (512 Mo) est trop juste.

```bash
pip install huggingface_hub
hf auth login                                                   # jeton « write »
python deploy/deploy_hf_space.py --space <compte>/snap-sudoku-api
# l'API répond ensuite sur https://<compte>-snap-sudoku-api.hf.space/docs

SUDOKU_API_URL=https://<compte>-snap-sudoku-api.hf.space streamlit run app/streamlit_app.py
python scripts/load_test_api.py --url https://<compte>-snap-sudoku-api.hf.space --label cloud
```

Le script prépare le dossier du Space (`Dockerfile.api` sur le port 7860 imposé par Hugging Face, code,
config, poids) et l'envoie ; Hugging Face construit l'image.

## Latence mesurée

`scripts/load_test_api.py` envoie les 41 photos de test à l'API, une par une puis avec 4 clients en
parallèle, et sépare le temps passé dans le serveur (`X-Process-Time-ms`) du reste (réseau, encodage).
Les résultats sont dans [results/api_latency_local.md](results/api_latency_local.md) (et
`api_latency_cloud.md` une fois l'API déployée), et dans l'expérience MLflow `api_latency`.
