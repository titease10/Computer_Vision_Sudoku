# Comparaison des approches

*Généré par `scripts/benchmark.py` le 2026-12-18 — Intel64 Family 6 Model 198 Stepping 2, GenuineIntel, 20 threads PyTorch, CPU. Dataset 967b7fbeaaad. Ne pas éditer à la main.*

## Sur les 41 photos réelles de test

| Approche | Réseaux | Taille des modèles | Paramètres | Coins à < 3 % | Cases justes | Sudokus résolus | Signalés ambigus | Solutions fausses | Latence p50 | Latence p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| OpenCV seul (HOG + k-NN) | 0 | 3,1 Mo | 0,00 M | 82,5 % | 95,1 % | 53,7 % | 9,8 % | 0,0 % | 497 ms | 789 ms |
| OpenCV + YOLO-cls | 1 | 3,2 Mo | 1,54 M | 75,0 % | 97,5 % | 95,1 % | 2,4 % | 0,0 % | 302 ms | 456 ms |
| YOLO seul (cadre + YOLO-cls) | 2 | 8,7 Mo | 4,15 M | 9,8 % | 88,3 % | 36,6 % | 0,0 % | 2,4 % | 303 ms | 779 ms |
| Cascade YOLO → OpenCV → YOLO-cls | 2 | 8,7 Mo | 4,15 M | 75,6 % | 99,4 % | 95,1 % | 2,4 % | 0,0 % | 333 ms | 723 ms |

Le modèle k-NN n'a pas de paramètres appris : sa « taille » est celle des exemples mémorisés.

## Temps moyen par étape (photos réelles de test, CPU)

| Approche | Détection YOLO | Coins + redressement | Lecture des 81 cases (×4 orientations) | Réparation + résolution | Total moyen |
|---|---|---|---|---|---|
| OpenCV seul (HOG + k-NN) | 0 ms | 202 ms | 237 ms | 16 ms | 561 ms |
| OpenCV + YOLO-cls | 0 ms | 217 ms | 85 ms | 16 ms | 319 ms |
| YOLO seul (cadre + YOLO-cls) | 67 ms | 21 ms | 173 ms | 52 ms | 319 ms |
| Cascade YOLO → OpenCV → YOLO-cls | 64 ms | 201 ms | 91 ms | 16 ms | 392 ms |

## Robustesse par type de photo : sudokus résolus

| Jeu | Images | OpenCV seul (HOG + k-NN) | OpenCV + YOLO-cls | YOLO seul (cadre + YOLO-cls) | Cascade YOLO → OpenCV → YOLO-cls |
|---|---|---|---|---|---|
| Photos réelles de test | 41 | 53,7 % | 95,1 % | 36,6 % | 95,1 % |
| réelles + flou | 41 | 9,8 % | 82,9 % | 7,3 % | 82,9 % |
| réelles + bruit | 41 | 48,8 % | 70,7 % | 31,7 % | 70,7 % |
| réelles sous-exposées | 41 | 41,5 % | 63,4 % | 19,5 % | 63,4 % |
| réelles en basse résolution (320 px) | 41 | 29,3 % | 82,9 % | 24,4 % | 92,7 % |
| réelles + JPEG très compressé | 41 | 2,4 % | 82,9 % | 36,6 % | 82,9 % |
| réelles à l'envers | 41 | 58,5 % | 97,6 % | 41,5 % | 97,6 % |
| Page imprimée : scan | 15 | 0,0 % | 100,0 % | 100,0 % | 100,0 % |
| Page imprimée : de biais | 15 | 40,0 % | 100,0 % | 0,0 % | 100,0 % |
| Page imprimée : à 90° | 15 | 73,3 % | 100,0 % | 6,7 % | 100,0 % |
| Page imprimée : ombre forte | 15 | 86,7 % | 100,0 % | 0,0 % | 100,0 % |
| Page imprimée : floue | 15 | 46,7 % | 93,3 % | 0,0 % | 93,3 % |
| Page imprimée : sombre et bruitée | 15 | 20,0 % | 60,0 % | 0,0 % | 100,0 % |
| Capture d'écran, thème clair | 15 | 0,0 % | 100,0 % | 100,0 % | 100,0 % |
| Capture d'écran, thème sombre | 15 | 0,0 % | 93,3 % | 0,0 % | 93,3 % |
| Grille entièrement manuscrite | 15 | 0,0 % | 86,7 % | 0,0 % | 86,7 % |
| Imprimée + réponses au stylo | 15 | 0,0 % | 93,3 % | 13,3 % | 93,3 % |
| 2 à 4 grilles par page (synth.) | 15 | 0,0 % | 0,0 % | 15,6 % | 100,0 % |
| 2 vraies photos côte à côte | 14 | 35,7 % | 50,0 % | 28,6 % | 96,4 % |
| Photos du groupe | 2 | 0,0 % | 0,0 % | 0,0 % | 100,0 % |

## Robustesse par type de photo : cases lues correctement

| Jeu | Images | OpenCV seul (HOG + k-NN) | OpenCV + YOLO-cls | YOLO seul (cadre + YOLO-cls) | Cascade YOLO → OpenCV → YOLO-cls |
|---|---|---|---|---|---|
| Photos réelles de test | 41 | 95,1 % | 97,5 % | 88,3 % | 99,4 % |
| réelles + flou | 41 | 89,9 % | 96,5 % | 76,4 % | 97,7 % |
| réelles + bruit | 41 | 94,0 % | 93,7 % | 79,9 % | 93,6 % |
| réelles sous-exposées | 41 | 89,7 % | 84,2 % | 80,0 % | 88,5 % |
| réelles en basse résolution (320 px) | 41 | 83,9 % | 87,6 % | 84,2 % | 99,2 % |
| réelles + JPEG très compressé | 41 | 87,0 % | 97,3 % | 87,6 % | 98,6 % |
| réelles à l'envers | 41 | 95,6 % | 97,6 % | 88,9 % | 99,4 % |
| Page imprimée : scan | 15 | 39,5 % | 100,0 % | 99,5 % | 100,0 % |
| Page imprimée : de biais | 15 | 98,4 % | 100,0 % | 61,2 % | 100,0 % |
| Page imprimée : à 90° | 15 | 99,5 % | 100,0 % | 74,8 % | 100,0 % |
| Page imprimée : ombre forte | 15 | 98,6 % | 100,0 % | 73,5 % | 100,0 % |
| Page imprimée : floue | 15 | 81,1 % | 100,0 % | 58,6 % | 100,0 % |
| Page imprimée : sombre et bruitée | 15 | 57,7 % | 79,8 % | 63,5 % | 99,9 % |
| Capture d'écran, thème clair | 15 | 68,4 % | 100,0 % | 99,8 % | 100,0 % |
| Capture d'écran, thème sombre | 15 | 46,9 % | 98,8 % | 0,0 % | 98,8 % |
| Grille entièrement manuscrite | 15 | 77,4 % | 99,7 % | 79,3 % | 99,6 % |
| Imprimée + réponses au stylo | 15 | 89,1 % | 99,5 % | 86,7 % | 99,5 % |
| 2 à 4 grilles par page (synth.) | 15 | 43,1 % | 43,3 % | 83,8 % | 100,0 % |
| 2 vraies photos côte à côte | 14 | 69,4 % | 70,0 % | 85,1 % | 99,4 % |
| Photos du groupe | 2 | 26,5 % | 21,0 % | 33,3 % | 100,0 % |

## Robustesse par type de photo : signalés ambigus (solution montrée, à vérifier)

| Jeu | Images | OpenCV seul (HOG + k-NN) | OpenCV + YOLO-cls | YOLO seul (cadre + YOLO-cls) | Cascade YOLO → OpenCV → YOLO-cls |
|---|---|---|---|---|---|
| Photos réelles de test | 41 | 9,8 % | 2,4 % | 0,0 % | 2,4 % |
| réelles + flou | 41 | 7,3 % | 4,9 % | 0,0 % | 4,9 % |
| réelles + bruit | 41 | 7,3 % | 0,0 % | 0,0 % | 0,0 % |
| réelles sous-exposées | 41 | 14,6 % | 0,0 % | 0,0 % | 0,0 % |
| réelles en basse résolution (320 px) | 41 | 9,8 % | 4,9 % | 0,0 % | 4,9 % |
| réelles + JPEG très compressé | 41 | 4,9 % | 9,8 % | 2,4 % | 9,8 % |
| réelles à l'envers | 41 | 12,2 % | 0,0 % | 0,0 % | 0,0 % |
| Page imprimée : scan | 15 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| Page imprimée : de biais | 15 | 40,0 % | 0,0 % | 0,0 % | 0,0 % |
| Page imprimée : à 90° | 15 | 20,0 % | 0,0 % | 0,0 % | 0,0 % |
| Page imprimée : ombre forte | 15 | 6,7 % | 0,0 % | 0,0 % | 0,0 % |
| Page imprimée : floue | 15 | 0,0 % | 6,7 % | 0,0 % | 6,7 % |
| Page imprimée : sombre et bruitée | 15 | 6,7 % | 0,0 % | 0,0 % | 0,0 % |
| Capture d'écran, thème clair | 15 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| Capture d'écran, thème sombre | 15 | 0,0 % | 6,7 % | 0,0 % | 6,7 % |
| Grille entièrement manuscrite | 15 | 0,0 % | 13,3 % | 6,7 % | 13,3 % |
| Imprimée + réponses au stylo | 15 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| 2 à 4 grilles par page (synth.) | 15 | 0,0 % | 0,0 % | 4,4 % | 0,0 % |
| 2 vraies photos côte à côte | 14 | 0,0 % | 0,0 % | 3,6 % | 0,0 % |
| Photos du groupe | 2 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |

## Robustesse par type de photo : solutions fausses

| Jeu | Images | OpenCV seul (HOG + k-NN) | OpenCV + YOLO-cls | YOLO seul (cadre + YOLO-cls) | Cascade YOLO → OpenCV → YOLO-cls |
|---|---|---|---|---|---|
| Photos réelles de test | 41 | 0,0 % | 0,0 % | 2,4 % | 0,0 % |
| réelles + flou | 41 | 7,3 % | 0,0 % | 0,0 % | 0,0 % |
| réelles + bruit | 41 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| réelles sous-exposées | 41 | 2,4 % | 0,0 % | 2,4 % | 0,0 % |
| réelles en basse résolution (320 px) | 41 | 2,4 % | 0,0 % | 4,9 % | 0,0 % |
| réelles + JPEG très compressé | 41 | 0,0 % | 0,0 % | 2,4 % | 0,0 % |
| réelles à l'envers | 41 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| Page imprimée : scan | 15 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| Page imprimée : de biais | 15 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| Page imprimée : à 90° | 15 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| Page imprimée : ombre forte | 15 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| Page imprimée : floue | 15 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| Page imprimée : sombre et bruitée | 15 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| Capture d'écran, thème clair | 15 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| Capture d'écran, thème sombre | 15 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| Grille entièrement manuscrite | 15 | 0,0 % | 0,0 % | 6,7 % | 0,0 % |
| Imprimée + réponses au stylo | 15 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| 2 à 4 grilles par page (synth.) | 15 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| 2 vraies photos côte à côte | 14 | 3,6 % | 0,0 % | 0,0 % | 0,0 % |
| Photos du groupe | 2 | 50,0 % | 0,0 % | 0,0 % | 0,0 % |

## Variantes de la cascade retenue

Mêmes images ; seule change la ligne indiquée. Latences sur les 41 photos réelles de test.

| Variante | Résolus (test) | Lecture des cases (moyenne) | Latence moyenne | p50 | p95 | Manuscrit | Stylo | Écran sombre | Ambigus (toutes images) | Solutions fausses (toutes images) |
|---|---|---|---|---|---|---|---|---|---|---|
| Cascade YOLO → OpenCV → YOLO-cls | 95,1 % | 91 ms | 392 ms | 333 ms | 723 ms | 86,7 % | 93,3 % | 93,3 % | 2,5 % | 0,0 % |
| Cascade, 4 orientations toujours lues | 95,1 % | 221 ms | 520 ms | 490 ms | 589 ms | 86,7 % | 93,3 % | 93,3 % | 2,5 % | 0,0 % |
| Cascade, classifieur cells_v2 (sans manuscrit) | 97,6 % | 105 ms | 486 ms | 423 ms | 634 ms | 0,0 % | 46,7 % | 93,3 % | 1,4 % | 0,4 % |
| Cascade, sans repli par homographie | 92,7 % | 75 ms | 357 ms | 336 ms | 482 ms | 86,7 % | 93,3 % | 20,0 % | 2,5 % | 0,0 % |
| Cascade, sans contrôle d'ambiguïté | 97,6 % | 72 ms | 340 ms | 316 ms | 475 ms | 93,3 % | 93,3 % | 93,3 % | 0,0 % | 1,0 % |
