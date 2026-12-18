# Latence de l'API (cloud)

*`scripts/load_test_api.py` le 2026-12-18 23:30, 41 photos de test envoyées en JPEG, 41 requêtes par phase. Généré, ne pas éditer.*

| Phase | Requêtes | Erreurs | Latence client p50 | p95 | max | Temps serveur p50 | Réseau + (dé)sérialisation p50 | Débit | Résolus |
|---|---|---|---|---|---|---|---|---|---|
| 1 client | 41 | 0 | 303 ms | 823 ms | 890 ms | 252 ms | 51 ms | 2.60 req/s | 95 % |
| 4 clients en parallèle | 41 | 0 | 1439 ms | 1960 ms | 2745 ms | 944 ms | 495 ms | 2.75 req/s | 95 % |

Image non valide : réponse HTTP 400 (attendu 400). Premier appel /health : 143 ms.
