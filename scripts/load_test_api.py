"""Latence de l'API mesurée côté client, en local ou sur le cloud.

Envoie les photos de test à POST /v1/solve, d'abord une par une (latence ressentie par un utilisateur),
puis avec plusieurs clients en parallèle (débit). Compte aussi les erreurs.

    uvicorn api.main:app --port 8000 &
    python scripts/load_test_api.py --url http://localhost:8000 --n 60 --concurrency 4
    python scripts/load_test_api.py --url https://<espace>.hf.space --label cloud

Sortie : docs/results/api_latency_<label>.md (+ json), et un run MLflow (expérience api_latency).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sudoku_cv.config import load_config  # noqa: E402


def one(client: httpx.Client, url: str, data: bytes) -> dict:
    t0 = time.perf_counter()
    try:
        r = client.post(f"{url}/v1/solve", files={"image": ("photo.jpg", data, "image/jpeg")})
        ms = (time.perf_counter() - t0) * 1000
        body = r.json() if r.status_code == 200 else {}
        return {"ok": r.status_code == 200, "code": r.status_code, "client_ms": ms,
                "server_ms": float(r.headers.get("X-Process-Time-ms", "nan")), "model_ms": body.get("inference_ms"),
                "solved": body.get("status") == "solved"}
    except httpx.HTTPError as exc:
        return {"ok": False, "code": type(exc).__name__, "client_ms": (time.perf_counter() - t0) * 1000}


def stats(rows: list[dict], wall: float) -> dict:
    ok = [r for r in rows if r["ok"]]
    c = np.array([r["client_ms"] for r in ok]) if ok else np.array([np.nan])
    s = np.array([r["server_ms"] for r in ok]) if ok else np.array([np.nan])
    return {"requests": len(rows), "errors": len(rows) - len(ok), "error_rate": 1 - len(ok) / len(rows),
            "client_p50_ms": float(np.percentile(c, 50)), "client_p95_ms": float(np.percentile(c, 95)),
            "client_max_ms": float(c.max()), "server_p50_ms": float(np.nanpercentile(s, 50)),
            "network_overhead_p50_ms": float(np.percentile(c, 50) - np.nanpercentile(s, 50)),
            "throughput_rps": len(ok) / wall, "solved_rate": float(np.mean([r["solved"] for r in ok])) if ok else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=41, help="nombre de requêtes par phase")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--label", default="local")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    url = args.url.rstrip("/")
    cfg = load_config()
    photos = sorted((cfg.path("data", "grid_det") / "images/test").glob("*.jpg"))
    if not photos:  # sans data/ : les images de la doc
        photos = sorted((ROOT / "docs/img").glob("*.jpg"))
    payloads = [p.read_bytes() for p in photos]

    with httpx.Client(timeout=120) as client:
        t0 = time.perf_counter()
        health = client.get(f"{url}/health").json()  # réveille aussi un service cloud endormi (cold start)
        cold_ms = (time.perf_counter() - t0) * 1000
        info = client.get(f"{url}/info").json()
        print("health :", health, f"({cold_ms:.0f} ms)")
        one(client, url, payloads[0])  # échauffement
        t0 = time.perf_counter()
        seq = [one(client, url, payloads[k % len(payloads)]) for k in range(args.n)]
        seq_stats = stats(seq, time.perf_counter() - t0)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(args.concurrency) as pool:
            par = list(pool.map(lambda k: one(client, url, payloads[k % len(payloads)]), range(args.n)))
        par_stats = stats(par, time.perf_counter() - t0)
        bad = [one(client, url, b"pas une image"), ]
    result = {"url": url, "label": args.label, "date": time.strftime("%Y-%m-%d %H:%M"), "first_health_ms": cold_ms,
              "info": info, "sequential": seq_stats, f"concurrent_{args.concurrency}": par_stats,
              "bad_input_status": bad[0]["code"]}
    out = ROOT / "docs/results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"api_latency_{args.label}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    f = lambda v: f"{v:.0f} ms"  # noqa: E731
    md = [f"# Latence de l'API ({args.label})\n",
          f"*`scripts/load_test_api.py` le {result['date']}, {len(payloads)} photos de test envoyées en JPEG, "
          f"{args.n} requêtes par phase. Généré, ne pas éditer.*\n",
          "| Phase | Requêtes | Erreurs | Latence client p50 | p95 | max | Temps serveur p50 | Réseau + (dé)sérialisation p50 | Débit | Résolus |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in (("1 client", seq_stats), (f"{args.concurrency} clients en parallèle", par_stats)):
        md.append(f"| {name} | {s['requests']} | {s['errors']} | {f(s['client_p50_ms'])} | {f(s['client_p95_ms'])} | "
                  f"{f(s['client_max_ms'])} | {f(s['server_p50_ms'])} | {f(s['network_overhead_p50_ms'])} | "
                  f"{s['throughput_rps']:.2f} req/s | {100 * s['solved_rate']:.0f} % |")
    md += ["", f"Image non valide : réponse HTTP {result['bad_input_status']} (attendu 400). "
           f"Premier appel /health : {cold_ms:.0f} ms.", ""]
    (out / f"api_latency_{args.label}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    if not args.no_mlflow:
        import mlflow

        mlflow.set_tracking_uri(cfg.tracking_uri)
        mlflow.set_experiment("api_latency")
        with mlflow.start_run(run_name=args.label):
            mlflow.log_params({"url": url, "n": args.n, "concurrency": args.concurrency})
            mlflow.log_metrics({f"seq_{k}": v for k, v in seq_stats.items()})
            mlflow.log_metrics({f"par_{k}": v for k, v in par_stats.items()})
            mlflow.log_artifact(str(out / f"api_latency_{args.label}.md"))


if __name__ == "__main__":
    main()
