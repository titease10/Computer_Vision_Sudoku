# Préparation de la finale : retours du jury et réponses

Chaque remarque de la présentation de mi-parcours, ce qui a été fait, et où le trouver.
Les cases non cochées demandent une action humaine (photos, compte cloud, répétition).

## Remarques générales

| Remarque | Fait | Où |
|---|---|---|
| Donner accès au code, README de reproduction | [x] dépôt public, README refait (installation, reproduction de zéro, résultats, API) | [README](../README.md), [doc 12](12_mlflow_reproductibilite.md) |
| Comparaison chiffrée des approches : performance et temps, puis taille et robustesse | [x] 4 approches × 20 jeux, latence par étape, taille, paramètres | [results/benchmark.md](results/benchmark.md), [doc 9](09_comparaison_approches.md) |
| API REST conteneurisée, MLflow et Docker montrés de bout en bout | [x] API FastAPI + Dockerfile.api + compose (API, app, MLflow) ; l'app consomme l'API | [doc 10](10_api_deploiement.md) |
| Élargir le test : photos du groupe, manuscrit vs captures d'écran, plusieurs grilles | [x] jeux générés (manuscrit MNIST, captures clair/sombre, multi-grilles) ; [ ] **photos du groupe à compléter** | [doc 9](09_comparaison_approches.md), `scripts/label_photos.py` |

## Critères

| Critère | Note mi-parcours | Ce qui a été ajouté | Reste à faire (humain) |
|---|---|---|---|
| OM1 Données | 1/2 | découpage par grille vérifié automatiquement (`check_split.py`, aussi en CI) ; dataset versionné par manifeste (empreinte dans chaque run MLflow) ; jeux difficiles générés avec vérité exacte ; outil d'annotation des photos du groupe | **prendre ~30 photos** (manuscrit, écran, plusieurs grilles, journaux), les annoter avec `label_photos.py` |
| OM2 Modélisation | 2/2 | comparaison chiffrée des 4 approches (performance, temps, taille) | — |
| OM3 Évaluation | 1/2 | évaluation par étape (détection, coins, cases, solution), matrices de confusion dont 6/9, par type de photo, 468 images au lieu de 41 | élargir avec les photos du groupe |
| OM4 MLflow | 0/2 | runs `approach_comparison` (parent + 4 approches + 4 variantes de contrôle), `step_eval`, `api_latency` ; rapport de tous les runs ; reproduction depuis le repo | **montrer l'interface MLflow en direct** (scénario dans la doc 12) |
| OM5 Déploiement | 0/2 | API conteneurisée, gestion des erreurs, client avec reprises, latence mesurée, app branchée sur l'API, script de déploiement Hugging Face | **créer le compte Hugging Face et lancer `deploy/deploy_hf_space.py`**, puis `load_test_api.py --label cloud` |
| OM6 Ingénierie | 0/2 | config séparée (`config/config.yaml` + variables `SUDOKU_*`), CI GitHub Actions (tests, split, build et test de l'image), 62 tests, CONTRIBUTING | **chacun commite sous son nom** (Titien n'a aucun commit à son nom aujourd'hui) ; activer la CI (voir plus bas) |
| OM7 Communication | 1/2 | chiffres pour chaque compromis, découpage de la présentation en 3 parties | **répéter à trois**, chacun sa partie et ses questions |
| OC1 OpenCV | 1/2 | baseline OpenCV seule (coins + HOG/k-NN, sans réseau) dans le tableau final, avec ses chiffres et ses temps | — |
| OC2 Explicabilité | 0/2 | Grad-CAM + occlusion du classifieur, cas d'échec documentés avec images | — |
| OC3 Production | 0/2 | latence par étape et de bout en bout, gain de la cascade sur YOLO seul chiffré, garde-fous de temps (budget du solveur) | — |

## Actions humaines, dans l'ordre

1. **CI** : le jeton GitHub de cette machine n'a pas le droit `workflow`, donc `.github/workflows/ci.yml`
   n'est pas poussé. Une fois : `gh auth refresh -h github.com -s workflow`, puis
   `git add .github && git commit -m "CI GitHub Actions" && git push`.
2. **Cloud** : compte sur huggingface.co, jeton « write », puis
   `pip install huggingface_hub && hf auth login && python deploy/deploy_hf_space.py --space <compte>/snap-sudoku-api`.
   Mettre l'URL obtenue dans le README (section API) et lancer
   `python scripts/load_test_api.py --url https://<compte>-snap-sudoku-api.hf.space --label cloud`.
3. **Photos du groupe** : ~30 photos au téléphone, réparties à peu près ainsi : 8 journaux ou livres,
   6 grilles avec des chiffres écrits à la main, 6 photos d'écran ou captures d'écran (thème clair et sombre),
   5 pages avec plusieurs grilles, 5 cas difficiles (ombre, de biais, page courbée). Puis
   `python scripts/label_photos.py`, vérification à la main, `python scripts/benchmark.py`.
4. **Commits à son nom** : chaque membre configure `git config user.name/user.email` et pousse au moins
   sa partie (ex. Titien : relecture et commit de l'API ou des tests ; Aymeric : les photos du groupe).
5. **Présentation** : faite dans Claude Design (22 slides, lien partagé dans le groupe), parties réparties
   entre les trois membres : chaque slide indique dans ses notes qui la présente. Démo : l'app branchée sur l'API cloud, puis MLflow.

## Démo de la finale (5 min)

1. `docker compose up` déjà lancé : montrer `docker compose ps` (API + app), puis http://localhost:8000/docs.
2. App (http://localhost:8501) en mode API : une photo du groupe, puis une capture d'écran sombre, puis une
   page à plusieurs grilles.
3. `curl -F image=@photo.jpg localhost:8000/v1/solve` pour montrer la réponse JSON et les temps par étape ;
   puis un PDF pour montrer l'erreur 415.
4. MLflow : `approach_comparison` > dernier benchmark > comparer les 4 enfants.

## Résultats finaux à citer (benchmark du 18 décembre)

- Test (41 photos réelles) : cascade 95,1 % de sudokus résolus, 99,4 % des cases, 0 solution fausse,
  333 ms en médiane ; OpenCV seul 53,7 % ; YOLO seul 36,6 % ; OpenCV + YOLO-cls 95,1 %.
- 468 images au total : 0 solution fausse pour la cascade, 2,5 % des grilles signalées « à vérifier ».
- Gain de la cascade sur YOLO seul : +58,5 points de sudokus résolus pour +73 ms.
- Variantes : sans contrôle d'ambiguïté, 1,0 % de solutions fausses ; sans repli par homographie, écrans
  sombres à 20 % ; sans sortie anticipée, +157 ms de médiane pour le même résultat.
- API locale : 395 ms par requête en médiane, 0 erreur sur 82 requêtes, ≈ 2,2 requêtes/s.
