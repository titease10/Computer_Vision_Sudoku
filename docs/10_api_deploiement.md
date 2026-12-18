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
curl -F "image=@data/group_photos/livre_double_page.png" "http://localhost:8000/v1/solve?all_grids=true"
```

Réponse réelle (18 décembre, API locale, modèles `champion`), les tableaux 9 × 9 étant coupés après la
1re ligne. Photo du groupe : un livre ouvert sur deux grilles. La grille de gauche est résolue ; celle de
droite, couverte de notes au crayon, est déclarée insoluble au lieu d'être inventée :

```json
{
  "status": "solved",
  "n_grids": 2,
  "n_solved": 1,
  "image_size": [585, 398],
  "processing_scale": 1.0,
  "inference_ms": 1066.2,
  "grids": [
    {
      "index": 0,
      "n_grids": 2,
      "status": "solved",
      "bbox": [6.2, 72.6, 283.8, 330.0],
      "bbox_conf": 0.9333,
      "rotation": 0,
      "orientations_tried": 1,
      "warp": "dewarp",
      "raw_grid": [
        [9, 0, 0, 0, 7, 0, 0, 0, 0],
        "..."
      ],
      "grid": [
        [9, 0, 0, 0, 7, 0, 0, 0, 0],
        "..."
      ],
      "solution": [
        [9, 8, 1, 2, 7, 5, 4, 3, 6],
        "..."
      ],
      "confidence": [
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "..."
      ],
      "repaired": [],
      "ambiguous": [],
      "points": [
        [
          [33.6, 76.2],
          [61.3, 76.8],
          [88.0, 77.6],
          [114.2, 78.6],
          [141.5, 79.9],
          [168.4, 81.3],
          [194.3, 82.9],
          [221.5, 84.8],
          [248.1, 86.9],
          [273.5, 89.1]
        ],
        "..."
      ],
      "timings_ms": {"warp": 197.4, "classify": 74.6, "solve": 27.6, "detect": 118.1, "total": 1066.1}
    },
    {
      "index": 1,
      "n_grids": 2,
      "status": "unsolvable",
      "bbox": [312.6, 89.7, 573.8, 343.5],
      "bbox_conf": 0.9293,
      "rotation": 0,
      "orientations_tried": 4,
      "warp": "dewarp",
      "raw_grid": [
        [3, 2, 3, 9, 7, 0, 0, 3, 8],
        "..."
      ],
      "grid": null,
      "solution": null,
      "confidence": [
        [0.781, 1.0, 1.0, 1.0, 0.462, 0.623, 0.715, 0.518, 1.0],
        "..."
      ],
      "repaired": [],
      "ambiguous": [],
      "points": [
        [
          [323.0, 98.6],
          [349.5, 98.9],
          [375.4, 99.2],
          [401.1, 99.4],
          [427.8, 99.6],
          [454.1, 99.7],
          [480.5, 99.8],
          [508.0, 99.8],
          [535.0, 99.8],
          [561.4, 99.7]
        ],
        "..."
      ],
      "timings_ms": {"warp": 201.7, "classify": 211.4, "solve": 4.7, "detect": 118.1, "total": 1066.1}
    }
  ]
}
```

Statuts possibles d'une grille : `solved`, `ambiguous` (solution trouvée, mais une autre lecture plausible
d'une case en donne une autre : la solution est renvoyée avec la liste `ambiguous` des cases à vérifier),
`unsolvable`, `complete` (grille déjà remplie, typiquement une solution imprimée), `no_grid`. Le champ `warp`
dit si la grille a été redressée par suivi des traits (`dewarp`) ou par le repli sur une seule homographie
(`homography`).

## Gestion des erreurs

| Cas | Code | Exemple de réponse |
|---|---|---|
| Fichier absent | 422 | validation FastAPI |
| Format non géré (PDF, texte...) | 415 | `format non géré : application/pdf (JPEG ou PNG attendu)` |
| Fichier vide ou image illisible | 400 | `image illisible` |
| Fichier trop gros (> `api.max_upload_mb`) | 413 | `fichier trop gros (max 10 Mo)` |
| Modèles pas chargés | 503 | `modèles non chargés : ...` |
| Erreur imprévue | 500 | `{"detail": "erreur interne", "request_id": "..."}` (la trace reste dans les logs) |
| Aucune grille / grille illisible / lecture ambiguë | 200 | `status: "no_grid"`, `"unsolvable"` ou `"ambiguous"` : ce n'est pas une erreur du service |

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

## Mise en ligne : API locale + tunnel Cloudflare (retenu, gratuit)

Hugging Face Spaces était la cible prévue, mais la création du Space a été refusée le 18 décembre
(`402 Payment Required` : les Spaces Docker demandent désormais l'abonnement PRO). Les offres
d'hébergement gratuites restantes sont trop petites pour PyTorch (Render : 512 Mo) ou demandent une carte
bancaire (Google Cloud Run). On a donc retenu un **tunnel Cloudflare** : l'API tourne sur notre machine et
`cloudflared`, l'outil officiel de Cloudflare, gratuit et sans compte, lui donne une adresse publique en
https (`https://<mots>.trycloudflare.com`). Les requêtes passent réellement par Internet et par le réseau
de Cloudflare.

```bash
# une fois : télécharger cloudflared (github.com/cloudflare/cloudflared/releases) dans tools/cloudflared.exe
python deploy/start_tunnel.py          # API + tunnel, affiche l'adresse publique ; Ctrl+C pour arrêter
python deploy/start_tunnel.py --app    # + l'application Streamlit branchée sur l'adresse publique
python scripts/load_test_api.py --url https://<mots>.trycloudflare.com --label cloud
```

Limites, à dire clairement : l'API n'est en ligne que tant que la machine et le tunnel tournent, et
l'adresse change à chaque lancement. Pour un service permanent, le même conteneur se déploie tel quel sur
Hugging Face Spaces PRO (`deploy/deploy_hf_space.py`) ou sur un hébergeur à au moins 1 Go de RAM
(`deploy/render.yaml`).

Mesure à travers le tunnel (18 décembre, 41 photos de test, client sur la même machine que l'API, donc
aller-retour complet par Cloudflare) :

| Phase | Requêtes | Erreurs | Latence client p50 | p95 | max | Temps serveur p50 | Réseau + (dé)sérialisation p50 | Débit | Résolus |
|---|---|---|---|---|---|---|---|---|---|
| 1 client | 41 | 0 | 303 ms | 823 ms | 890 ms | 252 ms | 51 ms | 2.60 req/s | 95 % |
| 4 clients en parallèle | 41 | 0 | 1439 ms | 1960 ms | 2745 ms | 944 ms | 495 ms | 2.75 req/s | 95 % |

Le réseau ajoute environ 50 ms par requête (51 ms en médiane). Le temps serveur est le même qu'en local.

## Latence mesurée

`scripts/load_test_api.py` envoie les 41 photos de test à l'API, une par une puis avec 4 clients en
parallèle, et sépare le temps passé dans le serveur (`X-Process-Time-ms`) du reste (réseau, encodage).
Les résultats sont dans [results/api_latency_local.md](results/api_latency_local.md) (et
`api_latency_cloud.md` une fois l'API déployée), et dans l'expérience MLflow `api_latency`.

Mesure locale du 18 décembre (portable, CPU, 41 photos de test en JPEG) :

| Phase | Requêtes | Erreurs | Latence client p50 | p95 | max | Temps serveur p50 | Réseau + (dé)sérialisation p50 | Débit | Résolus |
|---|---|---|---|---|---|---|---|---|---|
| 1 client | 41 | 0 | 395 ms | 756 ms | 1321 ms | 392 ms | 3 ms | 2.23 req/s | 95 % |
| 4 clients en parallèle | 41 | 0 | 1642 ms | 3839 ms | 3846 ms | 1236 ms | 407 ms | 2.25 req/s | 95 % |

Avec 4 clients, le débit ne monte pas (≈ 2,2 requêtes/s) : le pipeline est protégé par un verrou et
traite une requête à la fois, les autres attendent (d'où un temps serveur de 1,2 s qui inclut l'attente).
Pour servir plus de monde, il faudrait plusieurs workers uvicorn (chacun charge ses modèles, ≈ 300 Mo) ou
un GPU. Le premier appel à `/health` prend environ 2 s : c'est la résolution de `localhost` sous Windows,
pas le service.
