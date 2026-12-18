"""Met l'API en ligne gratuitement : API locale + tunnel Cloudflare (adresse publique https).

L'API tourne sur cette machine ; `cloudflared` (outil officiel de Cloudflare, gratuit, sans compte) lui donne
une adresse publique https://<mots>.trycloudflare.com. Hugging Face demande un abonnement payant pour les
Spaces Docker, d'où ce choix. Limites : l'API n'est en ligne que tant que ce script tourne, et l'adresse
change à chaque lancement.

Prérequis (une fois) : télécharger cloudflared depuis https://github.com/cloudflare/cloudflared/releases
(Windows : cloudflared-windows-amd64.exe) et le mettre dans tools/cloudflared.exe (ou dans le PATH).

    python deploy/start_tunnel.py              # API + tunnel ; Ctrl+C pour tout arrêter
    python deploy/start_tunnel.py --app        # lance aussi l'application Streamlit branchée sur l'adresse publique
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def find_cloudflared() -> str:
    local = ROOT / "tools" / ("cloudflared.exe" if os.name == "nt" else "cloudflared")
    found = str(local) if local.exists() else shutil.which("cloudflared")
    if not found:
        sys.exit("cloudflared introuvable : voir le prérequis en tête de ce fichier.")
    return found


def wait_ok(url: str, timeout: float) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(url + "/health", timeout=10) as r:
                if b'"ok"' in r.read():
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--app", action="store_true", help="lancer aussi l'application Streamlit")
    args = parser.parse_args()
    local = f"http://127.0.0.1:{args.port}"
    procs = []
    try:
        print("démarrage de l'API…", flush=True)
        procs.append(subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1",
                                       "--port", str(args.port)], cwd=ROOT))
        if not wait_ok(local, 180):
            sys.exit("l'API ne répond pas sur " + local)
        print("ouverture du tunnel Cloudflare…", flush=True)
        tunnel = subprocess.Popen([find_cloudflared(), "tunnel", "--no-autoupdate", "--url", local],
                                  cwd=ROOT, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        procs.append(tunnel)
        public = None
        for line in tunnel.stderr:
            m = URL_RE.search(line)
            if m:
                public = m.group(0)
                break
        if public is None:
            sys.exit("le tunnel n'a pas donné d'adresse")
        print("attente de la propagation DNS (jusqu'à 2 min)…", flush=True)
        if not wait_ok(public, 180):
            print("attention : l'adresse ne répond pas encore depuis cette machine", flush=True)
        print(f"\nAPI publique : {public}\n  documentation : {public}/docs\n"
              f"  test de charge : python scripts/load_test_api.py --url {public} --label cloud\n", flush=True)
        if args.app:
            env = dict(os.environ, SUDOKU_API_URL=public)
            procs.append(subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py"],
                                          cwd=ROOT, env=env))
            print("application : http://localhost:8501 (branchée sur l'API publique)", flush=True)
        print("Ctrl+C pour tout arrêter.", flush=True)
        # vider la sortie du tunnel pour qu'il ne se bloque pas
        for _ in tunnel.stderr:
            pass
        tunnel.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for p in reversed(procs):
            p.terminate()


if __name__ == "__main__":
    main()
