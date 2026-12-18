"""Déploie l'API sur Hugging Face Spaces (Docker, offre gratuite : 2 vCPU, 16 Go de RAM).

Prérequis (une fois) :
    pip install huggingface_hub
    hf auth login            # jeton « write » créé sur https://huggingface.co/settings/tokens

Déploiement :
    python deploy/deploy_hf_space.py --space <compte>/snap-sudoku-api

Le script prépare un dossier avec Dockerfile.api (renommé Dockerfile), le code, la config et les poids,
crée le Space s'il n'existe pas et y envoie le tout. Hugging Face construit l'image et la lance ;
l'API répond ensuite sur https://<compte>-snap-sudoku-api.hf.space (documentation : /docs).

Pour que l'application locale l'utilise :
    SUDOKU_API_URL=https://<compte>-snap-sudoku-api.hf.space streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SPACE_README = """---
title: Snap Sudoku API
emoji: 🧩
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

API REST du projet Snap Sudoku : photo d'un sudoku papier -> grille lue et solution.
Documentation interactive : `/docs`. Code : https://github.com/titease10/Computer_Vision_Sudoku
"""


def stage(dest: Path) -> None:
    for folder in ("api", "src", "config", "models"):
        shutil.copytree(ROOT / folder, dest / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy(ROOT / "requirements-api.txt", dest)
    dockerfile = (ROOT / "Dockerfile.api").read_text(encoding="utf-8").replace("PORT=8000", "PORT=7860")
    (dest / "Dockerfile").write_text(dockerfile.replace("EXPOSE 8000", "EXPOSE 7860"), encoding="utf-8")
    (dest / "README.md").write_text(SPACE_README, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--space", required=True, help="identifiant du Space : <compte>/<nom>")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="prépare le dossier sans rien envoyer")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "space"
        stage(dest)
        if args.dry_run:
            print("dossier préparé :", sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())[:20], "...")
            return
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
        api.upload_folder(folder_path=str(dest), repo_id=args.space, repo_type="space",
                          commit_message="Déploiement de l'API Snap Sudoku")
    owner, name = args.space.split("/")
    print(f"Envoyé. Construction en cours : https://huggingface.co/spaces/{args.space}")
    print(f"API : https://{owner}-{name}.hf.space/docs")


if __name__ == "__main__":
    main()
