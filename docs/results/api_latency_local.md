# Latence de l'API (local)

*`scripts/load_test_api.py` le 2026-12-18 23:11, 41 photos de test envoyées en JPEG, 41 requêtes par phase. Généré, ne pas éditer.*

| Phase | Requêtes | Erreurs | Latence client p50 | p95 | max | Temps serveur p50 | Réseau + (dé)sérialisation p50 | Débit | Résolus |
|---|---|---|---|---|---|---|---|---|---|
| 1 client | 41 | 0 | 395 ms | 756 ms | 1321 ms | 392 ms | 3 ms | 2.23 req/s | 95 % |
| 4 clients en parallèle | 41 | 0 | 1642 ms | 3839 ms | 3846 ms | 1236 ms | 407 ms | 2.25 req/s | 95 % |

Image non valide : réponse HTTP 400 (attendu 400). Premier appel /health : 2097 ms.
