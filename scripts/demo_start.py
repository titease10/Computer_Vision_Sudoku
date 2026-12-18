"""Lance tout ce qu'il faut pour la soutenance, en une commande.

  1. l'interface MLflow (http://127.0.0.1:5000), sur mlflow.db : runs, benchmark, registre ;
  2. l'API FastAPI (http://127.0.0.1:8000, documentation sur /docs) ;
  3. le tunnel Cloudflare gratuit, qui donne une adresse publique https à l'API (sauf --no-tunnel) ;
  4. l'application Streamlit (http://localhost:8501), branchée sur l'API (publique si le tunnel est ouvert).

Puis le script affiche les liens directs vers les vues MLflow à montrer (voir docs/DEMO.md).
Un service déjà lancé sur son port est réutilisé, pas relancé. Ctrl+C arrête ce que le script a lancé.

    python scripts/demo_start.py               # tout
    python scripts/demo_start.py --no-tunnel   # sans Internet : l'application passe par l'API locale
    python scripts/demo_start.py --open        # ouvre aussi les pages dans le navigateur
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy"))
from start_tunnel import URL_RE, find_cloudflared, wait_ok  # noqa: E402

TRACKING = "sqlite:///mlflow.db"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
if hasattr(sys.stdout, "reconfigure"):  # console Windows : afficher les accents et les flèches
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def port_busy(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_port(port: int, timeout: float) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if port_busy(port):
            return True
        time.sleep(1)
    return False


def mlflow_links(base: str) -> list[tuple[str, str]]:
    """Liens directs vers les vues à montrer, retrouvés par nom d'expérience dans mlflow.db."""
    try:
        from mlflow.tracking import MlflowClient
        client = MlflowClient(tracking_uri=TRACKING)
    except Exception as exc:  # mlflow absent ou base illisible
        return [("MLflow", f"{base}  ({exc})")]
    links = [("Expériences", f"{base}/#/experiments")]

    def chart(name: str, label: str, filt: str = "") -> None:
        exp = client.get_experiment_by_name(name)
        if exp is None:
            return
        url = f"{base}/#/experiments/{exp.experiment_id}/runs?compareRunsMode=CHART"
        if filt:
            url += "&searchFilter=" + urllib.parse.quote(filt)
        links.append((label, url))

    bench = client.get_experiment_by_name("approach_comparison")
    if bench is not None:
        parents = [r for r in client.search_runs([bench.experiment_id], order_by=["attributes.start_time DESC"],
                                                 max_results=50)
                   if "mlflow.parentRunId" not in r.data.tags]
        if parents:
            chart("approach_comparison", "Benchmark (8 approches, vue graphique)",
                  f"tags.mlflow.parentRunId = '{parents[0].info.run_id}'")
        else:
            chart("approach_comparison", "Benchmark")
    chart("digit_classification", "Classifieur : versions cells_v1 → v3")
    chart("grid_detection", "Détecteur de grille")
    chart("api_latency", "Latence de l'API (local / cloud)")
    links.append(("Registre de modèles (alias champion)", f"{base}/#/models"))
    return links


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-tunnel", action="store_true", help="ne pas ouvrir d'adresse publique")
    parser.add_argument("--open", action="store_true", help="ouvrir les pages dans le navigateur")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--mlflow-port", type=int, default=5000)
    parser.add_argument("--app-port", type=int, default=8501)
    args = parser.parse_args()

    procs: list[subprocess.Popen] = []
    tunnel = None
    mlflow_url = f"http://127.0.0.1:{args.mlflow_port}"
    api_local = f"http://127.0.0.1:{args.api_port}"
    app_url = f"http://localhost:{args.app_port}"

    def start(name: str, port: int, cmd: list[str], env: dict | None = None) -> None:
        if port_busy(port):
            print(f"  {name} : déjà lancé sur le port {port}, réutilisé", flush=True)
            return
        print(f"  {name} : démarrage…", flush=True)
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))

    try:
        print("Lancement de la démo", flush=True)
        start("MLflow", args.mlflow_port, [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", TRACKING,
                                           "--host", "127.0.0.1", "--port", str(args.mlflow_port)],
              dict(os.environ, MLFLOW_DISABLE_AGENT_HINT="1"))
        start("API", args.api_port, [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1",
                                     "--port", str(args.api_port)])
        if not wait_ok(api_local, 180):
            sys.exit("l'API ne répond pas sur " + api_local)
        print("  API : prête (modèles chargés)", flush=True)

        api_for_app = api_local
        public = None
        if not args.no_tunnel:
            print("  tunnel Cloudflare : ouverture…", flush=True)
            tunnel = subprocess.Popen([find_cloudflared(), "tunnel", "--no-autoupdate", "--url", api_local],
                                      cwd=ROOT, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                      errors="replace")
            procs.append(tunnel)
            for line in tunnel.stderr:
                m = URL_RE.search(line)
                if m:
                    public = m.group(0)
                    break
            if public and wait_ok(public, 180):
                api_for_app = public
                print("  tunnel Cloudflare : adresse publique prête", flush=True)
            else:
                print("  tunnel Cloudflare : pas de réponse, l'application utilisera l'API locale", flush=True)

        start("Application", args.app_port, [sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py",
                                             "--server.port", str(args.app_port), "--server.headless", "true"],
              dict(os.environ, SUDOKU_API_URL=api_for_app))
        wait_port(args.app_port, 60)
        wait_port(args.mlflow_port, 60)

        print("\n=== Tout est prêt ===", flush=True)
        print(f"Application        {app_url}   (passe par {api_for_app})")
        print(f"API locale         {api_local}/docs")
        if public:
            print(f"API publique       {public}/docs")
            print(f"  test de charge : python scripts/load_test_api.py --url {public} --label cloud")
        print("\nMLflow :")
        links = mlflow_links(mlflow_url)
        for label, url in links:
            print(f"  {label:<40} {url}")
        print("\nDéroulé conseillé : docs/DEMO.md. Ctrl+C pour arrêter ce que ce script a lancé.", flush=True)
        if args.open:
            for url in [app_url, (public or api_local) + "/docs"] + [u for _, u in links[1:3]]:
                webbrowser.open(url)

        if tunnel is not None:  # vider la sortie du tunnel pour qu'il ne se bloque pas
            for _ in tunnel.stderr:
                pass
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in reversed(procs):
            p.terminate()


if __name__ == "__main__":
    main()
