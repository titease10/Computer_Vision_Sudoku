# Évaluation étape par étape

*Généré par `scripts/eval_steps.py`. Ne pas éditer à la main.*

## 1. Détection de la grille (YOLO11n), 41 photos de test

| Précision | Rappel | mAP50 | mAP50-95 |
|---|---|---|---|
| 99,7 % | 100,0 % | 0,995 | 0,921 |

Grille trouvée (au moins autant de grilles lues que de grilles présentes), pipeline retenu :

| Jeu | Images | Grilles présentes | Grilles trouvées |
|---|---|---|---|
| test | 41 | 41 | 100,0 % |
| test_blur | 41 | 41 | 100,0 % |
| test_noise | 41 | 41 | 100,0 % |
| test_dark | 41 | 41 | 100,0 % |
| test_lowres | 41 | 41 | 100,0 % |
| test_jpeg_q15 | 41 | 41 | 100,0 % |
| test_rot180 | 41 | 41 | 100,0 % |
| handwritten | 15 | 15 | 100,0 % |
| multi_real | 14 | 28 | 100,0 % |
| multi_synth | 15 | 45 | 100,0 % |
| partly_solved | 15 | 15 | 100,0 % |
| photo_blurry | 15 | 15 | 100,0 % |
| photo_dark_noisy | 15 | 15 | 100,0 % |
| photo_scan | 15 | 15 | 100,0 % |
| photo_shadow | 15 | 15 | 100,0 % |
| photo_sideways | 15 | 15 | 100,0 % |
| photo_tilted | 15 | 15 | 100,0 % |
| screenshot_dark | 15 | 15 | 100,0 % |
| screenshot_light | 15 | 15 | 100,0 % |
| group | 2 | 2 | 100,0 % |

## 2. Localisation des coins, 41 photos de test

Une photo est réussie si ses 4 coins sont à moins de 3 % du côté de la grille.

| Approche | Coins à < 3 % | Erreur médiane |
|---|---|---|
| cascade | 75,6 % | 2,2 % |
| yolo_only | 9,8 % | 4,8 % |
| opencv_yolocls | 75,0 % | 2,1 % |
| opencv_classic | 82,5 % | 1,5 % |

## 3. Lecture des cases seule (891 cases des 11 photos de test rg1990)

| Lecteur | Toutes les cases | Chiffres | Cases vides |
|---|---|---|---|
| YOLO11n-cls | 100,0 % | 100,0 % | 100,0 % |
| HOG + k-NN (OpenCV) | 96,6 % | 99,4 % | 95,1 % |

Par classe (YOLO11n-cls) :

| Classe | Cases | Précision | Rappel |
|---|---|---|---|
| vide | 577 | 100,0 % | 100,0 % |
| 1 | 39 | 100,0 % | 100,0 % |
| 2 | 22 | 100,0 % | 100,0 % |
| 3 | 37 | 100,0 % | 100,0 % |
| 4 | 34 | 100,0 % | 100,0 % |
| 5 | 44 | 100,0 % | 100,0 % |
| 6 | 32 | 100,0 % | 100,0 % |
| 7 | 35 | 100,0 % | 100,0 % |
| 8 | 40 | 100,0 % | 100,0 % |
| 9 | 31 | 100,0 % | 100,0 % |

![Matrice de confusion YOLO11n-cls](../img/confusion_cells_yolo.png) ![Matrice de confusion HOG + k-NN](../img/confusion_cells_knn.png)

Aucune case mal lue par YOLO11n-cls.


Confusions 6↔9 : 0 ; 1↔7 : 0 (YOLO11n-cls, cases isolées). Le 6 et le 9 ne se distinguent que par l'orientation : la lecture dans les 4 orientations les sépare grâce aux autres chiffres de la grille (voir le Grad-CAM, doc 11).

## 4. Lecture des cases dans le pipeline retenu, par type de photo

| Jeu | Cases justes | Chiffres justes | Vides justes | 6↔9 | 1↔7 | vide lu chiffre | chiffre lu vide |
|---|---|---|---|---|---|---|---|
| test | 99,4 % | 98,4 % | 100,0 % | 0 | 0 | 0 | 15 |
| test_blur | 97,7 % | 94,3 % | 99,6 % | 2 | 2 | 9 | 43 |
| test_noise | 93,6 % | 82,6 % | 100,0 % | 1 | 0 | 1 | 194 |
| test_dark | 88,5 % | 68,6 % | 100,0 % | 0 | 1 | 0 | 374 |
| test_lowres | 99,2 % | 97,9 % | 99,9 % | 1 | 0 | 2 | 13 |
| test_jpeg_q15 | 98,6 % | 96,8 % | 99,6 % | 0 | 1 | 8 | 23 |
| test_rot180 | 99,4 % | 98,4 % | 100,0 % | 1 | 0 | 0 | 15 |
| handwritten | 99,6 % | 99,1 % | 100,0 % | 0 | 0 | 0 | 0 |
| multi_real | 99,4 % | 98,6 % | 99,9 % | 0 | 0 | 2 | 7 |
| multi_synth | 100,0 % | 100,0 % | 100,0 % | 0 | 0 | 0 | 0 |
| partly_solved | 99,5 % | 99,2 % | 100,0 % | 0 | 0 | 0 | 0 |
| photo_blurry | 100,0 % | 100,0 % | 100,0 % | 0 | 0 | 0 | 0 |
| photo_dark_noisy | 99,9 % | 99,8 % | 100,0 % | 0 | 0 | 0 | 0 |
| photo_scan | 100,0 % | 100,0 % | 100,0 % | 0 | 0 | 0 | 0 |
| photo_shadow | 100,0 % | 100,0 % | 100,0 % | 0 | 0 | 0 | 0 |
| photo_sideways | 100,0 % | 100,0 % | 100,0 % | 0 | 0 | 0 | 0 |
| photo_tilted | 100,0 % | 100,0 % | 100,0 % | 0 | 0 | 0 | 0 |
| screenshot_dark | 98,8 % | 98,0 % | 99,8 % | 3 | 1 | 1 | 7 |
| screenshot_light | 100,0 % | 100,0 % | 100,0 % | 0 | 0 | 0 | 0 |
| group | 100,0 % | 100,0 % | 100,0 % | 0 | 0 | 0 | 0 |

![test](../img/confusion_pipeline_test.png) ![manuscrit](../img/confusion_pipeline_handwritten.png)

