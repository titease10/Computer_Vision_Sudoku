# Démo de la soutenance : tout lancer et quoi montrer

## Avant de passer (5 min avant)

```bash
python scripts/demo_start.py            # MLflow + API + tunnel Cloudflare + application
python scripts/demo_start.py --no-tunnel   # sans Internet : l'application passe par l'API locale
```

Le script démarre :

- l'interface MLflow (port 5000) ;
- l'API (port 8000) ;
- le tunnel ;
- l'application (port 8501).

Il réutilise un service déjà lancé, puis affiche toutes les adresses :

- **application publique** : `https://<mots>.trycloudflare.com`. Un second tunnel publie l'application : le
  jury peut l'ouvrir sur son téléphone et prendre une grille en photo ;
- application locale : http://localhost:8501, branchée sur l'API publique ;
- API publique : `https://<autres-mots>.trycloudflare.com/docs` ;
- liens directs MLflow : le benchmark en vue graphique (filtré sur le dernier run parent), les versions du
  classifieur, la latence de l'API et le registre.

Les deux adresses publiques changent à chaque lancement : les noter et les donner au jury. Seul le mini-jeu
caché de l'application (service local sur le port 8512) ne marche pas à distance ; la résolution de photos,
elle, passe entièrement par l'API et fonctionne depuis n'importe quel appareil.

Prérequis : `tools/cloudflared.exe` (voir [deploy/start_tunnel.py](../deploy/start_tunnel.py)) et
`mlflow.db` à la racine (rempli par les scripts d'entraînement, `scripts/benchmark.py` et
`scripts/load_test_api.py`).

## Déroulé (5 min)

### 1. Application, en mode API (Aymeric)

Onglet *Upload* :

1. `data/group_photos/journal_rose.png` : 57 chiffres ajoutés, environ 0,5 s.
2. La double page du livre : la grille de gauche est résolue, celle de droite est refusée.
3. Une capture d'écran sombre.

La barre latérale indique « REST API (adresse) » : l'application n'a pas les modèles.

### 2. Swagger, à l'adresse publique (Aymeric)

Sur `/docs` :

1. *POST /v1/solve*, puis *Try it out*.
2. Envoyer une photo et montrer le JSON : statut, grille, solution, temps par étape.
3. Envoyer un PDF pour montrer l'erreur 415.

### 3. MLflow, benchmark (Titien)

Lien « Benchmark » affiché par le script :

1. Taper `solved_rate` dans *Search metric charts* : cascade 0,95, OpenCV + YOLO-cls 0,95, OpenCV seul 0,54,
   YOLO seul 0,37.
2. Taper `test/step_ms` : le temps de chaque étape, par approche.
3. Vue liste : le run parent et ses 8 runs enfants (4 approches et 4 variantes de contrôle).

### 4. MLflow, entraînement et registre (Vincent)

1. Lien « Classifieur », puis taper `real_` : grilles parfaites 3 → 8 → 10 → 11 de cells_v1 à cells_v3.
2. Ouvrir le run `cells_v3`, onglet *Model metrics* : courbes d'entraînement.
3. Lien « Registre » : les deux modèles en version 2 avec l'alias `champion`, celui que charge l'API
   (`models.source: registry` dans `config/config.yaml`).

### Plan B (pas de réseau, ou un service qui ne démarre pas)

Les captures réelles sont dans le deck et dans `docs/img/screens/` :

- MLflow : benchmark, versions, courbes, registre et latence ;
- Swagger ;
- l'application en mode API.

Elles sont prises le 18 décembre 2026, à partir des runs qui ont produit les chiffres de la présentation.

## Où le benchmark apparaît dans la présentation

| Slide | Contenu |
|---|---|
| approches | tableau des 4 approches sur les 41 photos de test |
| **bench_mlflow** | capture réelle du run MLflow du benchmark : solved_rate et temps par étape, 8 runs enfants |
| robustesse | cascade contre OpenCV + YOLO-cls sur les jeux difficiles |
| gardefous | effet des variantes de contrôle (ambiguïté, repli par homographie) |
| latence | temps par étape, p50 et p95 |
| **mlflow_entrainement** | captures réelles : versions du classifieur, courbes de cells_v3, registre champion |
| **api_live** | captures réelles : Swagger à l'adresse publique, application branchée sur l'API |

## Refaire les captures

Les captures sont faites avec Playwright et Chrome en mode headless, MLflow lancé sur le port 5000.

- La vue graphique d'une expérience s'ouvre avec `#/experiments/<id>/runs?compareRunsMode=CHART`.
- On filtre les graphiques avec le champ *Search metric charts*.
- Les originaux pleine taille sont dans `docs/img/screens/`.
