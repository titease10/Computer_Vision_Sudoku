# 9. Comparaison chiffrée des approches

Les tableaux complets sont générés par `scripts/benchmark.py` dans
[results/benchmark.md](results/benchmark.md) (et `benchmark.json`), et enregistrés dans l'expérience
MLflow `approach_comparison` : un run parent `benchmark-<date>` et un run enfant par approche. Cette page
les commente. Tous les chiffres ci-dessous viennent du run du 18 décembre (cascade avec cells_v3).

```bash
python scripts/benchmark.py                                   # tout, environ 1 h sur CPU
python scripts/benchmark.py --datasets test --limit 5 --no-mlflow   # essai rapide
```

## Ce qu'on compare

Quatre approches, avec exactement le même post-traitement (4 orientations, réparation par les règles,
repli par homographie, contrôle d'ambiguïté, solveur). Seules la localisation de la grille et la lecture
des cases changent :

| Approche | Localisation de la grille | Lecture des cases |
|---|---|---|
| OpenCV seul | plus grand contour carré de la photo, suivi des traits | HOG + k-NN (aucun réseau) |
| OpenCV + YOLO-cls | idem | YOLO11n-cls |
| YOLO seul | cadre YOLO11n pris tel quel, une homographie | YOLO11n-cls |
| **Cascade (retenue)** | cadre YOLO11n, puis coins OpenCV dans le cadre et suivi des traits | YOLO11n-cls |

La référence sans réseau utilise HOG (calculé avec Sobel, OpenCV 5 n'ayant plus `HOGDescriptor`) et un
k-NN numpy (k = 7) entraîné sur les mêmes cases que le classifieur (`src/sudoku_cv/classic_reader.py`).

Jeux d'images (468 en tout, 512 grilles) :

- les **41 photos réelles de test** (jamais vues à l'entraînement, découpage par grille) ;
- ces 41 photos **dégradées** de 6 façons : flou, bruit, sous-exposition, 320 px, JPEG qualité 15,
  retournement (246 images) ;
- **179 images de stress** générées (`scripts/make_stress_sets.py`) : pages imprimées (scan, de biais, à 90°,
  ombre, floue, sombre et bruitée), captures d'écran claires et sombres, grilles entièrement manuscrites,
  grilles imprimées remplies au stylo, 2 à 4 grilles par page, 2 vraies photos côte à côte ;
- les **photos du groupe** vérifiées à la main (`labels/group_photos.json`, 2 pour l'instant).

## Résultat principal (41 photos de test)

| Approche | Réseaux | Taille | Cases justes | Sudokus résolus | Signalés ambigus | Solutions fausses | p50 | p95 |
|---|---|---|---|---|---|---|---|---|
| OpenCV seul | 0 | 3,1 Mo | 95,1 % | 53,7 % | 9,8 % | 0 % | 497 ms | 789 ms |
| OpenCV + YOLO-cls | 1 | 3,2 Mo | 97,5 % | 95,1 % | 2,4 % | 0 % | 302 ms | 456 ms |
| YOLO seul | 2 | 8,7 Mo | 88,3 % | 36,6 % | 0 % | 2,4 % | 303 ms | 779 ms |
| **Cascade** | 2 | 8,7 Mo | **99,4 %** | **95,1 %** | 2,4 % | **0 %** | 333 ms | 723 ms |

Lecture :

- **La lecture des chiffres compte le plus.** Avec la même géométrie, passer du HOG + k-NN au YOLO-cls fait
  passer les sudokus résolus de 53,7 % à 95,1 %. Le k-NN lit 96,6 % des cases isolées, mais une grille a
  81 cases : 0,966⁸¹ ≈ 6 % de grilles parfaites sans la réparation.
- **Le cadre YOLO seul ne suffit pas.** Un rectangle droit ne suit ni la perspective ni la courbure :
  9,8 % des photos ont leurs coins à moins de 3 % du côté, et 36,6 % des sudokus sont résolus, avec une
  solution fausse.
- **Sur ce test, la cascade égale OpenCV + YOLO-cls** en sudokus résolus (39 sur 41), avec 2 points de
  cases justes en plus. Les deux photos non résolues par la cascade sont w_image17 (grille coupée par le
  bord, refusée) et w_image1073 (solution juste mais signalée ambiguë). Le test contient surtout une grille
  bien cadrée par photo, le cas où OpenCV seul trouve déjà la grille.

## Robustesse : là où la cascade fait la différence

Sudokus résolus, extrait (tableau complet dans `results/benchmark.md`) :

| Type d'image | Images | OpenCV + YOLO-cls | YOLO seul | Cascade |
|---|---|---|---|---|
| 2 à 4 grilles par page | 15 | 0 % | 15,6 % | **100 %** |
| 2 vraies photos côte à côte | 14 | 50,0 % | 28,6 % | **96,4 %** |
| Page imprimée sombre et bruitée | 15 | 60,0 % | 0 % | **100 %** |
| Basse résolution (320 px) | 41 | 82,9 % | 24,4 % | **92,7 %** |
| Capture d'écran, thème sombre | 15 | 93,3 % | 0 % | 93,3 % |
| Grille entièrement manuscrite | 15 | 86,7 % | 0 % | 86,7 % |
| Imprimée + réponses au stylo | 15 | 93,3 % | 13,3 % | 93,3 % |
| Photo sous-exposée | 41 | 63,4 % | 19,5 % | 63,4 % |
| Photo bruitée | 41 | 70,7 % | 31,7 % | 70,7 % |
| Photos du groupe | 2 | 0 % | 0 % | **100 %** |

- Sans le cadre YOLO, OpenCV prend le plus grand contour : sur une page à plusieurs grilles, il prend le
  bloc entier et lit n'importe quoi (0 % sur 2 à 4 grilles par page, 0 % sur les photos du groupe).
- Sans OpenCV, le cadre droit décale les cases dès que la grille est de biais (0 % sur les pages de biais,
  6,7 % sur les pages à 90°).
- Les points faibles communs, sous-exposition et bruit, viennent de la lecture : un chiffre pâle est lu
  « vide » (374 cases sur les photos sous-exposées, voir [results/steps.md](results/steps.md)). La grille a
  alors plusieurs solutions et elle est refusée, pas résolue de travers.
- **Solutions fausses de la cascade sur les 468 images : 0.** YOLO seul en donne sur 5 jeux sur 20.

## Gain de la cascade sur YOLO seul

Sur le test : +58,5 points de sudokus résolus (36,6 → 95,1 %), +11,1 points de cases justes, une solution
fausse en moins, pour +73 ms de temps moyen (319 → 392 ms) : les coins et le suivi des traits coûtent
environ 180 ms de plus que l'homographie du cadre, mais la lecture est plus rapide (91 contre 173 ms)
parce qu'une grille bien redressée est lue sûrement à 0° et la sortie anticipée évite les 3 autres
orientations.

## Temps par étape (cascade, moyenne sur le test, CPU)

| Détection YOLO | Coins + suivi des traits | Lecture des 81 cases | Réparation + résolution | Total |
|---|---|---|---|---|
| 64 ms | 201 ms | 91 ms | 16 ms | 392 ms |

Le redressement fin (suivi des 20 traits, 100 intersections, remappage case par case) coûte plus cher que
les deux réseaux réunis. C'est le prix de la lecture des pages courbées.

**Précaution sur les temps.** Sur un portable, deux exécutions du même benchmark peuvent différer de 10 à
plus de 100 % pour une approche donnée (OpenCV + YOLO-cls : 132 ms de p50 au run précédent, 302 ms à
celui-ci ; l'ordinateur faisait d'autres calculs pendant une partie des runs). On ne compare donc que des
variantes mesurées dans le même run, et l'ordre de grandeur (quelques centaines de ms) plutôt que la
valeur exacte.

## Variantes de contrôle : chaque choix mesuré

Mêmes images, une seule chose change par ligne :

| Variante | Résolus (test) | Manuscrit | Écran sombre | Ambigus (468 images) | Solutions fausses (468 images) | p50 |
|---|---|---|---|---|---|---|
| **Cascade retenue** | 95,1 % | 86,7 % | 93,3 % | 2,5 % | **0 %** | 333 ms |
| sans contrôle d'ambiguïté | 97,6 % | 93,3 % | 93,3 % | 0 % | 1,0 % | 316 ms |
| sans repli par homographie | 92,7 % | 86,7 % | 20,0 % | 2,5 % | 0 % | 336 ms |
| 4 orientations toujours lues | 95,1 % | 86,7 % | 93,3 % | 2,5 % | 0 % | 490 ms |
| classifieur cells_v2 (sans manuscrit) | 97,6 % | 0 % | 93,3 % | 1,4 % | 0,4 % | 423 ms |

- **Contrôle d'ambiguïté** : sans lui, une photo du test de plus est « résolue » (w_image1073, juste), mais
  1 % des grilles de l'ensemble reçoivent une solution fausse. On garde le contrôle : une solution juste
  signalée « à vérifier » coûte moins cher qu'une solution fausse affichée avec assurance.
- **Repli par homographie** : indispensable aux captures d'écran sombres (20 → 93,3 %), et il rattrape
  w_image46 du test.
- **Sortie anticipée** : aucun résultat ne change, la lecture passe de 221 à 91 ms en moyenne et la
  latence médiane de 490 à 333 ms.
- **cells_v3 contre cells_v2** : v2 est meilleur d'une photo sur le test imprimé (97,6 % contre 95,1 %),
  mais il ne lit aucune grille manuscrite et donne des solutions fausses. On garde v3, en notant le
  défaut qu'il a introduit : un 1 imprimé un peu flou lu 4 à 95 % (doc 11).

## Ce qu'il faut garder en tête

- 41 photos de test et 27 grilles distinctes : une photo pèse 2,4 points. Une différence d'une photo
  entre deux approches n'est pas significative.
- Les seuils (réparation : alternative ≥ 1 % ; ambiguïté : chiffre sous 90 %, autre lecture ≥ 5 %) ont été
  réglés en regardant les erreurs des photos perturbées et des jeux générés, pas celles du test. Les jeux de
  stress ne sont donc pas tout à fait indépendants de ces choix.
- Les grilles manuscrites générées utilisent des chiffres MNIST du jeu de test, rendus par le même procédé
  que les cases d'entraînement de cells_v3 (chiffres MNIST d'entraînement) : le score manuscrit est
  optimiste (doc 11).
- La colonne « Coins à < 3 % » de `results/benchmark.md` est mesurée sur les points de la grille finalement
  retenue (après choix de l'orientation et repli éventuel). Elle dépend donc aussi de la lecture et ne
  mesure pas l'étape seule : pour l'étape seule, voir la doc 5 (YOLO + OpenCV 95,1 %, OpenCV seul 90,2 %,
  cadre seul 9,8 %).
