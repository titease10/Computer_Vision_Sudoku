import numpy as np

from sudoku_cv.pipeline import repair_grid
from test_solver import EASY


def _probs(grid, low=None):
    """Probabilités « classifieur » : 0,95 sur le bon chiffre. `low` = {case: (lu, 2e choix)}
    simule une case mal lue avec une faible confiance."""
    probs = np.full((81, 10), 0.005, dtype=np.float32)
    for k, v in enumerate(np.array(grid).ravel()):
        probs[k, v] = 0.955
    for k, (read, second) in (low or {}).items():
        probs[k] = 0.005
        probs[k, read], probs[k, second] = 0.55, 0.40
    return probs


def test_repair_keeps_correct_grid():
    grid, changes = repair_grid(_probs(EASY))
    assert grid == EASY and changes == []


def test_repair_fixes_empty_read_as_one():
    # case vide (0, 2) lue « 1 » (bord de grille, cas de la photo rg_18) : la grille lue n'a
    # plus une solution unique -> la réparation doit revenir au 2e choix (vide)
    grid, changes = repair_grid(_probs(EASY, low={2: (1, 0)}))
    assert grid == EASY
    assert changes == [(0, 2, 1, 0)]


def test_repair_fixes_two_misreads():
    # le 5 de (0, 0) lu 6, le 9 de (2, 1) lu 4
    grid, changes = repair_grid(_probs(EASY, low={0: (6, 5), 19: (4, 9)}))
    assert grid == EASY
    assert sorted(changes) == [(0, 0, 6, 5), (2, 1, 4, 9)]


def test_repair_gives_up_when_errors_are_confident():
    probs = _probs(EASY)
    probs[0] = 0.005
    probs[0, 6] = 0.955  # 5 lu 6 avec assurance : rien à faire avec 1 seul changement autorisé
    probs[19] = 0.005
    probs[19, 4] = 0.955
    assert repair_grid(probs, max_changes=1) is None


def test_repair_ignores_implausible_alternatives():
    # case vide (0, 2) lue « 1 », 2e choix « vide » à 0,4 % seulement : jugé quasi impossible, donc pas essayé
    probs = _probs(EASY)
    probs[2] = 0.0005
    probs[2, 1], probs[2, 0] = 0.95, 0.004
    assert repair_grid(probs) is None
    assert repair_grid(probs, min_alt_prob=0.0)[0] == EASY


def _grid_image(background: int, ink: int) -> np.ndarray:
    img = np.full((450, 450, 3), background, np.uint8)
    for i in range(10):  # les 20 traits de la grille
        img[i * 50:i * 50 + 3, :] = ink
        img[:, i * 50:i * 50 + 3] = ink
    img[100:120, 100:110] = ink  # un chiffre
    return img


def test_dark_grid_is_inverted():
    from sudoku_cv.pipeline import normalize_polarity

    dark = _grid_image(background=20, ink=230)  # capture d'écran en thème sombre
    out = normalize_polarity(dark)
    assert out[25, 25, 0] == 235 and out[105, 105, 0] == 25
    light = 255 - dark
    assert normalize_polarity(light) is light


def test_underexposed_light_page_is_not_inverted():
    # Fond clair photographié dans la pénombre : fond à 75, encre à 10. Un seuil absolu sur la
    # médiane (< 100) l'inversait à tort.
    from sudoku_cv.pipeline import normalize_polarity

    dim = _grid_image(background=75, ink=10)
    assert normalize_polarity(dim) is dim


def _confident_probs(grid, p=0.99):
    probs = np.full((81, 10), (1 - p) / 9)
    for i, v in enumerate(np.asarray(grid).ravel()):
        probs[i, v] = p
    return probs


def test_ambiguous_when_another_plausible_reading_is_also_a_valid_sudoku():
    # EASY[2][7] vaut 6 ; lu 5, la grille reste valide et à solution unique : deux solutions crédibles.
    from sudoku_cv.pipeline import ambiguous_cells

    probs = _confident_probs(EASY)
    probs[2 * 9 + 7] = 0.0
    probs[2 * 9 + 7, 6], probs[2 * 9 + 7, 5] = 0.55, 0.45
    assert ambiguous_cells(EASY, probs) == [(2, 7, 6, 5)]


def test_confident_reading_is_not_ambiguous():
    from sudoku_cv.pipeline import ambiguous_cells

    assert ambiguous_cells(EASY, _confident_probs(EASY)) == []
