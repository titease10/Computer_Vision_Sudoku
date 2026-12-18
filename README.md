# Snap Sudoku : résoudre un sudoku papier à partir d'une photo

On photographie une grille de journal ou de livre, et les chiffres manquants s'écrivent directement sur la
photo. Projet de computer vision de Vincent, Titien et Aymeric.

![L'application sur une page de livre courbée](docs/img/app_resolu.png)

**Résultats** (benchmark du 18 décembre, CPU de portable) :

- **95,1 %** des 41 photos réelles de test résolues, **99,4 %** des cases lues correctement ;
- **0 solution fausse** sur 468 images (photos de test, versions dégradées, captures d'écran, grilles
  manuscrites, pages à plusieurs grilles, photos du groupe) ;
- **333 ms** par photo en médiane, servie par une API REST dans un conteneur Docker.

Règle de conception : une solution fausse paraît crédible et l'utilisateur ne peut pas la repérer. Le
pipeline préfère donc répondre « illisible » ou « à vérifier » plutôt que d'inventer une solution.

## Comment ça marche

```
photo
 ├─ 1. détection de la grille      YOLO11n detect          cadre de chaque grille (plusieurs par page)
 ├─ 2. coins                       OpenCV, dans le cadre   quadrilatère, vérifié par les traits de la grille
 ├─ 3. redressement fin            suivi des 20 traits     grille plate, même sur une page courbée
 │                                 (repli : une homographie si la grille obtenue est insoluble)
 ├─ 4. lecture des 81 cases        YOLO11n-cls, 10 classes (0 = vide), dans les 4 orientations
 ├─ 5. réparation                  règles du sudoku        2ᵉ choix des cases les moins sûres
 ├─ 6. contrôle d'ambiguïté        une autre lecture plausible donne-t-elle une autre solution ?
 └─ 7. résolution et rendu         backtracking + MRV      chiffres écrits dans les cases vides
```

L'apprentissage sert aux deux étapes que des règles écrites à la main font mal : trouver une grille dans
une scène encombrée et reconnaître un chiffre. La géométrie et la logique du sudoku restent déterministes,
et chaque étape a sa propre mesure, ce qui permet de dire laquelle a lâché quand le résultat est faux.

## Comparaison des approches

Mêmes images et même post-traitement ; seules la localisation et la lecture changent
([doc 9](docs/09_comparaison_approches.md), tableaux complets dans
[docs/results/benchmark.md](docs/results/benchmark.md)).

| Approche | Taille | Cases justes | Sudokus résolus (test) | Solutions fausses (test) | p50 |
|---|---|---|---|---|---|
| OpenCV seul (coins + HOG/k-NN, aucun réseau) | 3,1 Mo | 95,1 % | 53,7 % | 0 % | 497 ms |
| OpenCV + YOLO-cls | 3,2 Mo | 97,5 % | 95,1 % | 0 % | 302 ms |
| YOLO seul (cadre + YOLO-cls) | 8,7 Mo | 88,3 % | 36,6 % | 2,4 % | 303 ms |
| **Cascade YOLO → OpenCV → YOLO-cls (retenue)** | 8,7 Mo | **99,4 %** | **95,1 %** | **0 %** | 333 ms |

Sur le test (une grille bien cadrée par photo), la cascade égale OpenCV + YOLO-cls. Elle fait la différence
sur les images difficiles : 2 à 4 grilles par page (100 % contre 0 %), deux vraies photos côte à côte
(96,4 % contre 50 %), page sombre et bruitée (100 % contre 60 %), basse résolution (92,7 % contre 82,9 %).
Ses points faibles : photos sous-exposées (63 %) et bruitées (71 %), où des chiffres pâles sont lus « vide ».

Évaluation par étape, matrices de confusion (dont 6/9) : [docs/results/steps.md](docs/results/steps.md).
Grad-CAM, cas d'échec et limites : [doc 11](docs/11_explicabilite_limites.md).

## Lancer le projet

### Avec Docker (le plus simple)

```bash
docker compose up --build            # API sur http://localhost:8000/docs, application sur http://localhost:8501
docker compose --profile mlflow up mlflow          # interface MLflow sur http://localhost:5000
docker compose --profile test run --rm tests       # tests unitaires dans le conteneur
```

Les poids servis sont dans le dépôt ([models/](models/README.md), 8,7 Mo) : l'API démarre sans données ni
entraînement.

### En local

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt            # Linux/Mac : .venv/bin/pip
.venv/Scripts/python -m pytest                           # 62 tests
.venv/Scripts/uvicorn api.main:app --port 8000           # API
SUDOKU_API_URL=http://localhost:8000 .venv/Scripts/streamlit run app/streamlit_app.py
```

Sans `SUDOKU_API_URL`, l'application charge les modèles elle-même.

### Configuration

Tous les réglages sont dans [config/config.yaml](config/config.yaml) : source des modèles (fichiers
locaux ou alias `champion` du registre MLflow), seuils du pipeline, limites de l'API, chemins des données.
Chaque clé peut être surchargée par une variable d'environnement `SUDOKU_<SECTION>_<CLÉ>`
(par exemple `SUDOKU_MODELS_SOURCE=registry`) ; `SUDOKU_CONFIG` désigne un autre fichier.

## API REST

| Route | Rôle |
|---|---|
| `GET /health` | état du service et des modèles |
| `GET /info` | version, empreinte SHA-256 des poids, réglages |
| `POST /v1/solve` | photo en multipart → statut, grilles lues, solutions, coins, temps par étape |
| `POST /v1/classify` | cases en base64 → chiffre lu et confiance |

```bash
curl -F "image=@data/group_photos/livre_double_page.png" "http://localhost:8000/v1/solve?all_grids=true"
```

Statuts : `solved`, `ambiguous` (solution renvoyée avec les cases à vérifier), `unsolvable`, `complete`,
`no_grid`. Erreurs : 415 (pas une image), 413 (trop lourd), 400 (illisible), 503 (modèles absents), 500 en
JSON avec un identifiant de requête.

**Mise en ligne gratuite** : `python deploy/start_tunnel.py` lance l'API et un tunnel Cloudflare qui lui
donne une adresse publique en https (Hugging Face exige un abonnement payant pour les Spaces Docker). À
travers Internet : 303 ms en médiane par requête, dont 51 ms de réseau, 0 erreur sur 82 requêtes. Détails,
limites et test de charge : [doc 10](docs/10_api_deploiement.md).

**Démo en une commande** : `python scripts/demo_start.py` lance l'interface MLflow, l'API, le tunnel et
l'application branchée sur l'API publique, puis affiche les liens directs vers le benchmark et le registre
dans MLflow. Déroulé de la démo : [docs/DEMO.md](docs/DEMO.md) ; captures réelles : [docs/img/screens/](docs/img/screens/).

## Suivi des expériences et reproductibilité

- **MLflow** (`mlflow.db`) : entraînements (`digit_classification`, `grid_detection`), évaluations
  (`pipeline_eval`, `step_eval`), benchmark (`approach_comparison` : un run parent, un run enfant par
  approche), latence de l'API (`api_latency`). Les deux modèles servis sont dans le registre, alias
  `champion`. Résumé de tous les runs : [docs/results/mlflow_runs.md](docs/results/mlflow_runs.md).
- **Données versionnées** : [labels/dataset_manifest.json](labels/dataset_manifest.json) donne l'empreinte
  SHA-256 de chaque image et son split. Le découpage se fait **par grille** (toutes les photos d'une même
  grille dans le même ensemble) : `python scripts/check_split.py` vérifie qu'aucune grille de test n'est vue
  à l'entraînement.
- **Reproduire de zéro** (données publiques, entraînement, évaluation, service) :
  [doc 12](docs/12_mlflow_reproductibilite.md).

## Organisation du dépôt

```
config/config.yaml       tous les réglages
src/sudoku_cv/           bibliothèque : détection, redressement, cases, classifieurs, solveur, pipeline,
                         évaluation, sérialisation, client de l'API
api/main.py              service FastAPI
app/                     application Streamlit
scripts/                 données, entraînement, benchmark, évaluation par étape, Grad-CAM, test de charge
models/                  poids servis (+ provenance)
labels/                  vérité terrain, manifeste du dataset, photos du groupe vérifiées
data/group_photos/       photos du groupe (les autres données ne sont pas versionnées)
docs/                    une page par étape, pistes abandonnées comprises ; docs/results/ est généré
tests/                   tests unitaires (pytest)
deploy/                  déploiement Hugging Face Spaces et Render
Dockerfile.api, Dockerfile, docker-compose.yml
```

## Documentation

Le [journal](docs/journal.md) raconte le projet au fil de l'eau : pistes essayées, problèmes, décisions.
L'index de toutes les pages est dans [docs/README.md](docs/README.md).

## Équipe

| Membre | Domaine |
|---|---|
| Vincent | données, entraînement des modèles, MLflow, explicabilité |
| Titien | pipeline, API, benchmark, tests |
| Aymeric | application, photos de test, documentation |

Règles de contribution : [CONTRIBUTING.md](CONTRIBUTING.md).

## Sources des données

rg1990 (MIT), wichtounet/sudoku_dataset (CC-BY-4.0), MNIST, Chars74K (chiffres imprimés, 882 polices),
et nos propres photos. Détails et licences : [doc 2](docs/02_donnees.md).
