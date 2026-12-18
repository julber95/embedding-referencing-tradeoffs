# Embedding vs referencing dans MongoDB

Projet NoSQL (Master 2) : à partir de quel workload le referencing devient-il meilleur que
l'embedding ? On compare trois modèles d'une application clients–commandes (embedding E,
referencing R, hybride H) sur trois cardinalités (5, 50, 500 commandes par client) et
38 workloads, puis on évalue un modèle de coût Σ pᵢ·tᵢ qui recommande un modèle.
Méthode et résultats : voir l'article.

## Installation

```bash
uv sync
docker compose up -d      # MongoDB 7.0.50, 4 Go, cache WiredTiger 1,5 Go (port 27017 libre)
```

## Reproduire

```bash
bash scripts/generate_all.sh                          # 3 jeux de données (graine 42)
uv run python scripts/load.py --cardinality 50        # charge un jeu dans les 3 modèles
MONGO_URI=mongodb://localhost:27017 uv run pytest     # tests (sans MONGO_URI : mongomock)
uv run python scripts/storage_report.py               # tableau stockage / duplication
uv run python -m bench.workloads                      # affiche les 38 workloads
uv run python -m bench.experiments --out results/rerun   # session 1 (810 runs, ~1 h 50)
uv run python -m analysis.calibrate                   # calibrage (360 runs) -> tᵢ
uv run python -m bench.query_stats                    # statistiques du profiler
uv run python -m analysis.observed                    # agrégation des mesures
uv run python -m analysis.evaluate                    # prédictions, recommandations, métriques
uv run python -m analysis.figures                     # figures de l'article
```

`--dry-run` liste les runs sans les lancer, `--resume` reprend une série interrompue.

## Organisation

| Dossier | Contenu |
| --- | --- |
| `data/` | générateur (Faker) : clients et commandes en JSON Lines |
| `models/` | E, R, H derrière une interface commune (`base.py`) : lectures R1–R5, écritures W1–W3 |
| `scripts/` | génération, chargement, rapport de stockage |
| `bench/` | workloads (`workloads.yaml`), séquences, runner, restauration, expériences, profiler |
| `analysis/` | calibrage, agrégation, évaluation du modèle de coût, figures |
| `tests/` | équivalence des modèles, reproductibilité des séquences, analyse |
| `results/` | mesures et sorties (voir ci-dessous) |
| `figures/` | PDF des figures de l'article |

## Modèles

| | Embedding (E) | Referencing (R) | Hybride (H, subset pattern) |
| --- | --- | --- | --- |
| Collections | `customers` avec tableau `orders` | `customers`, `orders` | `customers` (+ 5 dernières commandes), `orders` |
| Index ajouté | `orders._id` (multikey) | `(customer_id, _id)` | `(customer_id, _id)` |
| Fiche complète (R4) | 1 requête | 2 requêtes | 1 si ≤ 5 commandes, sinon 2 |
| Ajout de commande (W3) | `$push` | `insert_one` | insertion + mise à jour de la copie |

Les trois modèles renvoient exactement les mêmes données (vérifié par `tests/test_equivalence.py`).

## Protocole en bref

- 10 000 opérations par run, 500 lectures de chauffe, 5 répétitions (graines 42 à 46), write concern `w:1`.
- Base restaurée côté serveur (`$out` + `fsync`) depuis une copie de référence avant chaque run.
- Séquences déterministes : chaque modèle rejoue exactement les mêmes opérations.

## Résultats

| Dossier | Contenu |
| --- | --- |
| `results/raw/` | session 1 : E et R, scénarios et trajectoires A, B (810 runs) |
| `results/session2/` | session 2 : H sur S/A/B, trajectoire C pour E/R/H (900 runs) |
| `results/calibration/` | calibrage (`unit_costs.csv`) et 50 runs d'ancrage |
| `results/analysis/` | agrégats, prédictions, métriques, basculements, tableaux LaTeX |
| `results/storage.*` | tableau de stockage et duplication |
| `results/query_stats.csv` | documents examinés, taille des réponses par opération |

`raw/`, `session2/` et `calibration/` ont chacun un README (format, environnement, bruit).

Le tableau de stockage de l'article a été relevé juste après le chargement (MongoDB 7.0.48,
second poste). Relancé sur des bases déjà restaurées par le banc d'essai, `storageSize` diffère.

## Équipe

BERNARDI Julien (données et modèles), KIEKEN Alexandre (benchmark et analyse),
LEGER Jules (modèle hybride et article).
