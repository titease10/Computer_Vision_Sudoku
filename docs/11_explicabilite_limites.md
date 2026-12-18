# 11. Explicabilité, cas d'échec, limites et éthique

## Où regarde le classifieur de chiffres ?

`scripts/gradcam.py` produit deux cartes pour chaque case :

- **Grad-CAM** (couche 4 de YOLO11n-cls, carte 8×8 pour une case de 64×64) : le gradient du score de la
  classe prédite par rapport aux activations, moyenné par canal, sert de poids ; la somme pondérée des
  activations, passée en ReLU, dit quelles zones ont poussé vers cette classe. On ne prend pas la
  dernière couche, dont la carte ne fait que 2×2 à cette taille d'entrée.
- **Occlusion** : on cache un carré de 16 px qui glisse sur la case, et on mesure la baisse de probabilité
  de la classe prédite. Plus lent, mais sans hypothèse sur l'architecture : elle confirme (ou non) Grad-CAM.

Le script vérifie d'abord que son prétraitement redonne exactement les probabilités du pipeline.

![Grad-CAM, un exemple par classe](img/gradcam_digits.png)

*Ligne 1 : la case. Ligne 2 : Grad-CAM. Ligne 3 : occlusion (rouge = zone décisive).*

Toutes les cases de la figure sont lues correctement, avec une confiance de 1,00. L'occlusion est la
plus lisible : la zone décisive est la barre du 7, la hampe du 1, la boucle du 6 et du 8, le centre du 4,
c'est-à-dire le trait qui distingue chaque chiffre de ses voisins. Pour la case vide, la carte est diffuse :
le modèle n'a rien de précis à regarder, ce qui est attendu. Grad-CAM, avec sa carte 8×8 pour une case de
64 px, est plus grossier et porte des artefacts sur les bords (traits de grille) ; il concorde avec
l'occlusion sur la plupart des chiffres, mais on ne s'appuie pas sur lui seul.

### 6 et 9

![6 et 9, et les mêmes tournés de 180°](img/gradcam_6_9.png)

Un 6 tourné de 180° est lu 9, et un 9 tourné est lu 6, chaque fois avec une confiance de 1,00. Le
modèle n'a pas tort : la case seule ne contient pas l'information. L'occlusion montre que la décision
dépend de la position de la boucle par rapport à la hampe ; retournée, cette forme est exactement celle
de l'autre chiffre. C'est la raison de la lecture dans les 4 orientations (doc 6) : les 80 autres cases
de la grille fixent le sens. Résultat mesuré (`docs/results/steps.md`) : 0 confusion 6↔9 sur les cases
isolées et sur le test, 1 seule sur les 41 photos de test retournées à 180°, 3 sur les captures d'écran
sombres (15 images).

### Les erreurs

![Cases mal lues](img/gradcam_errors.png)

Le classifieur ne fait aucune erreur sur les 891 cases isolées du test : la figure montre donc des
chiffres manuscrits MNIST (jeu de test, jamais vus), posés sur une case blanche sans quadrillage, un rendu
différent de celui de l'entraînement. Sur environ 360 chiffres tirés au hasard, 62 sont mal lus (environ
1 sur 6). Les cartes montrent des chiffres ouverts ou penchés (un 4 ouvert lu 9, un 7 barré lu 1, un 2 à
boucle lu 8) : les confiances sont souvent basses (0,34 à 0,79), ce qui permet au pipeline de douter,
mais pas toujours (un 6 très penché lu 4 à 1,00).

C'est la limite principale de la lecture du manuscrit : les grilles manuscrites du benchmark (86,7 % de
sudokus résolus, 99,1 % des chiffres lus) sont générées par le même procédé que les cases d'entraînement
de cells_v3. Ce score est optimiste ; la lecture de vraies grilles écrites au stylo reste à mesurer.

## Cas d'échec documentés

Chaque cas est tiré du benchmark final (`docs/results/benchmark.md`) ou du journal.

| Cas | Ce qui se passe | Réponse du pipeline | Correction |
|---|---|---|---|
| Grille coupée par le bord (w_image17, test) | le contour n’est pas fermé, les coins sont faux, 64 cases sur 81 lues justes | `unsolvable`, aucune solution inventée | aucune : la grille est incomplète, c'est un refus voulu |
| Un 1 imprimé un peu flou lu 4 à 95 % (w_image46, test) | cells_v3 (avec manuscrit) est trop sûr de lui : le vrai chiffre est à 0,4 %, sous le seuil de 1 % de la réparation | sans repli : `unsolvable` | repli par homographie sur les mêmes coins : la grille redressée autrement est lue juste et résolue |
| Capture d’écran en thème sombre (12 sur 15 ratées avant correction) | polarité corrigée, mais les traits très fins font dérailler le suivi des 20 traits, la grille est tordue | `unsolvable` | repli par homographie : 3 → 14 sur 15 |
| Photo sous-exposée (fond vers 70-90) | la règle de polarité (seuil absolu) inversait la grille | 0 sur 41 résolues | règle relative (fond plus proche des pixels sombres ou clairs) : 0 → 26 sur 41 |
| Un 1 manuscrit lu 2 à 48 % (handwritten_00) | la grille lue reste valide et a une solution unique, fausse : les règles ne voient rien | solution fausse | contrôle d'ambiguïté : la 2ᵉ lecture donne aussi une grille valide, statut `ambiguous`, case signalée |
| Un 2 lu 3 à 71 % sur écran sombre (screenshot_dark_00) | même mécanisme | solution fausse | contrôle d'ambiguïté |
| Un 2 imprimé lu à 87 % (w_image1073, test) | lecture juste, mais un 3 donnerait aussi une grille valide | `ambiguous` : solution juste, montrée avec la case à vérifier | aucune : c'est le prix du contrôle (2,5 % des grilles signalées) |
| Chiffres pâles ou bruités | lus « vide » : 374 cases sur les 41 photos sous-exposées, 194 avec du bruit | grille à plusieurs solutions, refusée | piste : entraîner le classifieur sur ces dégradations |
| Notes au crayon dans les cases (livre, photo du groupe) | petits chiffres candidats lus comme des chiffres | `unsolvable` | aucune : refus voulu |

Bilan sur les 468 images du benchmark : 0 solution fausse pour la cascade retenue ; sans le contrôle
d'ambiguïté, 1,0 % des grilles auraient reçu une solution fausse.

## Limites

- **Le test réel reste petit** : 41 photos et 27 grilles distinctes ; chaque photo pèse 2,4 points.
  Les 425 images ajoutées (perturbations, jeux générés) mesurent la robustesse, pas la performance sur de
  vraies photos d'utilisateurs : elles sont synthétiques ou dérivées des mêmes 41 photos.
- **Le test a guidé des choix.** Les erreurs du test ont motivé l'orientation, la réparation et le
  redressement fin ; le seuil de 1 % de la réparation et ceux du contrôle d'ambiguïté (90 %, 5 %) ont été choisis en
  regardant les erreurs des photos perturbées et des jeux générés. Les chiffres de ces jeux sont donc un peu optimistes. Seules de nouvelles photos (celles du
  groupe) donnent une mesure vraiment indépendante.
- **Domaine** : grilles 9×9 classiques uniquement (pas de sudoku 6×6, killer, samouraï) ; des grilles
  imprimées de journaux surtout français et allemands, et des polices d'imprimerie.
- **Le vrai manuscrit** : mesuré seulement sur des grilles générées (voir ci-dessus) ; sur des chiffres
  MNIST rendus autrement, environ 1 sur 6 est mal lu.
- **Photos sombres ou bruitées** : 63 % des photos sous-exposées et 71 % des photos bruitées sont
  résolues ; l'erreur dominante est un chiffre pâle lu « vide ».
- **Une requête à la fois** : l'API traite les requêtes l'une après l'autre (≈ 2,2 requêtes/s sur CPU).
- **Annotations au crayon** (petits chiffres candidats dans les cases) : illisibles, la grille est refusée.
- **Grilles coupées par le bord** de la photo : impossibles à lire en entier, refusées.
- **Une seule bonne réponse possible** : le pipeline suppose une solution unique. Une grille de magazine
  mal conçue (plusieurs solutions) est refusée, ce qui est le comportement voulu.

## Éthique et usage responsable

- **Données** : jeux publics sous licence (rg1990 : MIT ; wichtounet/sudoku_dataset : CC-BY-4.0 ;
  Chars74K et MNIST pour les chiffres, usage de recherche/enseignement). Les sources sont citées dans la
  [doc 2](02_donnees.md). Les photos du groupe sont les nôtres.
- **Vie privée** : l'API ne stocke aucune photo. Elle les traite en mémoire et ne journalise que la
  méthode, le chemin, le code, la durée et un identifiant de requête. Une photo de journal peut contenir
  autre chose qu'un sudoku (une adresse, un visage en arrière-plan) : rien n'en est conservé.
- **Honnêteté de la réponse** : une solution fausse affichée avec assurance est pire qu'un « je ne sais
  pas ». Tout le pipeline est réglé dans ce sens : réparation limitée (2 cases, alternatives plausibles
  seulement, budget de temps), refus d'une grille sans solution unique, statut « ambiguë » quand une
  autre lecture plausible donne une autre solution, confiance de chaque case affichée
  et cases douteuses signalées, cases réparées marquées en orange, et correction manuelle possible dans
  l'application avant de résoudre.
- **Usage** : l'application donne la solution, ce qui peut retirer l'intérêt du jeu. Le mode « pas à
  pas » montre le raisonnement du solveur plutôt que la seule réponse.
- **Sobriété** : deux modèles « nano » (8,7 Mo, 4,2 M paramètres en tout), une inférence de 333 ms en
  médiane sur un CPU de portable ; pas de GPU nécessaire, ni pour l'inférence ni pour l'entraînement.
