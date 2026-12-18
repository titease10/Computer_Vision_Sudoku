"""Configuration, sérialisation de l'API, lecteur classique et métriques d'évaluation."""
import numpy as np

from sudoku_cv.classic_reader import ClassicDigitReader, features
from sudoku_cv.config import ROOT, load_config
from sudoku_cv.evaluation import Sample, corner_error, summarize
from sudoku_cv.pipeline import PipelineResult
from sudoku_cv.serialize import result_from_dict, result_to_dict
from test_solver import EASY


def test_config_defaults_and_env_override():
    cfg = load_config(env={})
    assert cfg["pipeline"]["repair"] is True
    assert cfg.path("models", "grid_weights") == ROOT / "models/grid_detector.pt"
    cfg = load_config(env={"SUDOKU_PIPELINE_REPAIR": "false", "SUDOKU_PIPELINE_MAX_GRIDS": "2",
                           "SUDOKU_API_CORS_ORIGINS": "http://a,http://b"})
    assert cfg["pipeline"]["repair"] is False and cfg["pipeline"]["max_grids"] == 2
    assert cfg["api"]["cors_origins"] == ["http://a", "http://b"]
    assert cfg.tracking_uri.startswith("sqlite:///") and cfg.tracking_uri.endswith("mlflow.db")


def test_serialize_roundtrip_with_scale():
    pts = np.stack(np.meshgrid(np.arange(10) * 10.0, np.arange(10) * 10.0), -1)[..., ::-1].astype(np.float32)
    res = PipelineResult(status="solved", bbox=np.array([0, 0, 90, 90.0]), bbox_conf=0.9, grid=EASY, raw_grid=EASY,
                         solution=EASY, confidence=np.ones((9, 9)), points=pts, repaired=[(0, 2, 1, 0)],
                         timings={"total": 0.5}, flat=np.zeros((45, 45, 3), np.uint8))
    d = result_to_dict(res, include_flat=True, scale=0.5)  # photo réduite de moitié avant traitement
    back = result_from_dict(d)
    assert back.grid == EASY and back.repaired == [(0, 2, 1, 0)]
    assert np.allclose(back.points, pts * 2) and np.allclose(back.bbox, [0, 0, 180, 180])
    assert back.flat.shape == (45, 45, 3) and abs(back.timings["total"] - 0.5) < 1e-6


def test_classic_reader_learns_simple_shapes():
    rng = np.random.default_rng(0)
    blank = lambda: np.full((64, 64, 3), 230, np.uint8) + rng.integers(0, 10, (64, 64, 3), dtype=np.uint8)  # noqa: E731
    bar = lambda: np.where(np.arange(64)[None, :, None] // 8 == 4, 20, blank()).astype(np.uint8)  # noqa: E731
    r = ClassicDigitReader(k=3)
    r.X = np.stack([features(blank()) for _ in range(5)] + [features(bar()) for _ in range(5)])
    r.y = np.array([0] * 5 + [1] * 5)
    probs = r.predict_probs([blank(), bar()])
    assert probs.shape == (2, 10) and list(probs.argmax(1)) == [0, 1]
    assert np.allclose(probs.sum(1), 1)


def test_corner_error_is_rotation_invariant():
    truth = np.array([[0, 0], [90, 0], [90, 90], [0, 90]], np.float32)
    pts = np.stack(np.meshgrid(np.arange(10) * 10.0, np.arange(10) * 10.0), -1).astype(np.float32)
    res = PipelineResult(status="solved", points=np.rot90(pts, 1).copy())
    assert corner_error(res, truth) < 1e-6
    res.points = pts + 9  # décalage de 10 % du côté
    assert abs(corner_error(res, truth) - np.hypot(9, 9) / 90) < 1e-4


def test_summarize_counts_multi_grids():
    s = Sample("x", "multi", ROOT, [EASY, EASY])
    assert s.solutions[0] is not None
    row = {"n_grids_true": 2, "n_grids_found": 2, "grids_solved": 1, "all_solved": False, "wrong_solutions": 0,
           "cells_correct": 162, "cells_total": 162, "digits_total": 60, "empty_total": 102, "digits_correct": 60,
           "empty_correct": 102, "corner_error": None,
           "timings": {"total": 1.0, "detect": 0.1, "warp": 0.2, "classify": 0.5, "solve": 0.2}}
    m = summarize([row])
    assert m["solved_rate"] == 0.5 and m["image_all_solved_rate"] == 0.0 and m["cell_accuracy"] == 1.0
