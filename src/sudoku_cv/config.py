"""Lecture de config/config.yaml, avec remplacement par variables d'environnement.

    from sudoku_cv.config import load_config, ROOT
    cfg = load_config()
    cfg["pipeline"]["device"]              # "cpu"
    cfg.path("models", "grid_weights")     # chemin absolu

Une variable SUDOKU_<SECTION>_<CLÉ> remplace la valeur correspondante (SUDOKU_PIPELINE_REPAIR=false).
SUDOKU_CONFIG désigne un autre fichier de configuration.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "config" / "config.yaml"


class Config(dict):
    def path(self, section: str, key: str) -> Path:
        """Valeur lue comme un chemin ; un chemin relatif part de la racine du dépôt."""
        p = Path(self[section][key])
        return p if p.is_absolute() else ROOT / p

    @property
    def tracking_uri(self) -> str:
        """URI MLflow ; une base SQLite relative est rattachée à la racine du dépôt."""
        uri = self["mlflow"]["tracking_uri"]
        prefix = "sqlite:///"
        if uri.startswith(prefix) and not Path(uri[len(prefix):]).is_absolute():
            return prefix + (ROOT / uri[len(prefix):]).as_posix()
        return uri


def _parse(raw: str, current: Any) -> Any:
    """Convertit le texte d'une variable d'environnement dans le type de la valeur qu'elle remplace."""
    if isinstance(current, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, list):
        return json.loads(raw) if raw.strip().startswith("[") else [s.strip() for s in raw.split(",") if s.strip()]
    return raw


def load_config(path: Optional[Path] = None, env: Optional[dict] = None) -> Config:
    env = os.environ if env is None else env
    path = Path(path or env.get("SUDOKU_CONFIG") or DEFAULT_PATH)
    cfg = Config(yaml.safe_load(path.read_text(encoding="utf-8")))
    for section, values in cfg.items():
        if not isinstance(values, dict):
            continue
        for key, value in values.items():
            name = f"SUDOKU_{section}_{key}".upper()
            if name in env:
                values[key] = _parse(env[name], value)
    return cfg
