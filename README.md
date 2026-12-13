# Projet NoSQL – Embedding vs referencing

## Mise en route

```bash
uv sync
docker compose up -d                 # MongoDB 7.0.50, 4 Go de mémoire, cache WiredTiger 1,5 Go
bash scripts/generate_all.sh         # 3 jeux de données (cardinalité 5, 50, 500)
uv run python scripts/load.py --cardinality 50
MONGO_URI=mongodb://localhost:27017 uv run pytest tests/
uv run python -m bench.experiments --out results/rerun   # toutes les expériences (~1 h 50)
```

Le port 27017 doit être libre (arrêter un `mongod` local : `sudo systemctl stop mongod`).

## Partie P1 – Données et modèles

### Données (`data/generate.py`)

| Entité | Champs |
| --- | --- |
| Client | `_id`, `name`, `email`, `city`, `signup_date` |
| Commande | `_id`, `customer_id`, `date`, `status`, `amount`, `items[]` |
| Article (dans une commande) | `product_id`, `name`, `quantity`, `unit_price` |

- Relation 1 client → N commandes. Le nombre de commandes par client suit une loi uniforme
  sur [1, 2C − 1], de moyenne C (la cardinalité).
- Les articles restent toujours dans la commande : ils ne sont jamais lus seuls.
- Les trois jeux ont environ **500 000 commandes** chacun ; seule leur répartition change
  (100 000 clients × 5, 10 000 × 50, 1 000 × 500). Le volume total est donc constant et
  seule la cardinalité varie entre les expériences.
- Une commande fait environ 760 octets. À cardinalité 500, le plus gros client (999 commandes)
  pèse environ 0,8 Mo, bien sous la limite de 16 Mo d'un document MongoDB.
- Même `--seed` → mêmes fichiers.

### Modèles (`models/`)

| | Embedding | Referencing | Hybride (subset pattern) |
| --- | --- | --- | --- |
| Collections | `customers` (commandes dans le tableau `orders`) | `customers`, `orders` | `customers` (+ `recent_orders`, `n_orders`), `orders` |
| Index | `orders._id` | `{customer_id: 1, _id: 1}` | `{customer_id: 1, _id: 1}` |
| Lire un client | 1 requête, projection sans les commandes | 1 requête | 1 requête, projection sans le subset |
| Lire les commandes d'un client | 1 requête | 1 requête (index composé) | 1 requête sur `orders` |
| Fiche client + commandes | 1 requête | 2 requêtes | 1 requête si le client a ≤ K commandes, sinon 2 |
| Lire les 5 dernières commandes (R5) | 1 requête, projection `$slice` | 1 requête (index composé, tri décroissant + `limit`) | 1 requête, lecture du subset |
| Lire une commande | 1 requête, projection `$elemMatch` | 1 requête | 1 requête sur `orders` |
| Modifier une commande | `$set` sur `orders.$.status` | `$set` sur la commande | 2 écritures : `orders` puis la copie |
| Ajouter une commande | `$push` : le document client grossit | `insert_one` | 3 requêtes : vérification, `insert_one`, `$push` borné à K |

Toutes les méthodes renvoient les **mêmes structures** dans les trois modèles (contrat 1,
voir `models/base.py`). Chaque modèle compte ses requêtes dans `n_queries`.
L'hybride garde les K = 5 dernières commandes dans le client (`subset_size`), et toutes
les commandes dans `orders`. `FakeModel` permet de développer le runner sans base.

```python
from pymongo import MongoClient
from models import EmbeddingModel
m = EmbeddingModel(MongoClient()["nosql_embedding_card50"])
m.get_customer_orders(42)
m.storage_stats()   # size, storageSize, totalIndexSize, count
```

### Tests (`tests/test_equivalence.py`)

Sur 100 identifiants tirés au hasard, avant et après 100 séries d'écritures identiques,
les trois modèles doivent renvoyer exactement les mêmes données. Sans `MONGO_URI`, les tests
tournent sur une base simulée (mongomock) ; le test de `storage_stats` demande un vrai MongoDB.

### Stockage et duplication (`scripts/storage_report.py`)

```bash
uv run python scripts/storage_report.py      # 3 modèles × cardinalités 5, 50, 500
```

Charge chaque jeu dans chaque modèle (sauf s'il est déjà chargé), puis écrit
`results/storage.csv`, `results/storage.md` et `results/storage.tex` (tableau pour l'article).
Duplication = octets des copies `recent_orders` / taille totale des données ; seul l'hybride duplique.

### Reste à faire

- [x] Lancer les tests contre le vrai MongoDB (`MONGO_URI=...`).
- [x] Modèle hybride (bonus) : *subset pattern*.
- [x] Tableau de taille et de duplication par modèle et par cardinalité, pour l'article.
- [ ] Rédaction de la partie « données et modèles » de l'article.

## Partie P2 – Workloads, runner et expériences

### Workloads (`workloads.yaml`, `bench/workloads.py`)

Les clés sont les noms des méthodes du contrat 1, les fréquences des fractions qui somment à 1.

| Expérience | Workloads | Ce qui varie |
| --- | --- | --- |
| `S` | `crm`, `consultation`, `mixed`, `logistics`, `transactional` | les 5 scénarios de l'article |
| `A` | `crm_w15` … `crm_w75` (11) | part d'écritures de 15 à 75 % par pas de 6, mix interne de CRM conservé |
| `B` | `crm_to_consultation_00` … `_10` (11) | CRM → Consultation, 85 % de lectures constantes |
| `C` | `crm_r4_to_r5_00` … `_10` (11) | depuis CRM, les 40 % de R4 passent à R5 (5 dernières commandes) : R4 de 40 à 0 %, R5 de 0 à 40 %, le reste inchangé |

R5 (`get_recent_orders`) a été ajoutée après les 810 runs de `results/raw/` : elle est à 0 dans
les scénarios, donc dans `S`, `A` et `B`, dont les séquences restent identiques à l'octet près
(vérifié par `tests/test_sequence_reproducibility.py`).

```bash
uv run python -m bench.workloads     # affiche les 38 workloads développés
```

### Séquence d'un run (`bench/sequence.py`)

Tout est tiré à l'avance depuis la graine : chaque modèle rejoue exactement les mêmes opérations.

- Nombre de chaque opération = quota exact (plus fort reste), puis ordre mélangé.
- Identifiants tirés uniformément parmi les clients et commandes **initiaux**.
- `update_order` / `update_customer` changent toujours la valeur (statut / ville différents de l'actuel).
- `add_order` insère une commande construite comme dans le générateur, d'identifiant croissant
  après le plus grand identifiant initial, statut `pending`.
- Warm-up : 500 **lectures seules** (même mix relatif que les lectures du workload), non mesurées,
  pour ne pas modifier la base.

### Runner (`bench/runner.py`)

Un run = warm-up puis 10 000 opérations mesurées une par une (`time.perf_counter()`, de l'appel
au retour du résultat complet, ramasse-miettes Python suspendu). Write concern **`w:1`**
(journal non forcé, valeur par défaut de MongoDB). Le runner s'arrête si une lecture ne trouve
rien ou si une écriture ne modifie pas exactement un document (base non restaurée).

```bash
uv run python -m bench.runner --model embedding --cardinality 50 --workload crm --repetition 1
```

### Restauration (`bench/restore.py`)

Chaque (modèle, cardinalité) a une base de référence `nosql_<model>_card<C>_ref`, chargée une fois
et jamais modifiée. Avant chaque run, ses collections sont recopiées côté serveur (`$out`) dans
la base de travail `nosql_<model>_card<C>`, les index recréés, puis un `fsync` force l'écriture
sur disque (0,8 à 2 s par restauration).

```bash
uv run python -m bench.restore --cardinality 50 --repeat 3   # prépare les références, chronomètre
```

### Expériences (`bench/experiments.py`)

Boucle cardinalité → répétition → workload → modèle ; l'ordre des modèles alterne d'une répétition
à l'autre (E puis R, puis R puis E). Répétition r = graine 41 + r (42 à 46). Le script refuse
d'écraser des résultats existants ; `--resume` saute les runs déjà faits.

```bash
uv run python -m bench.experiments --dry-run                            # liste les 1 140 runs
uv run python -m bench.experiments --cardinalities 50 --workloads crm   # pilote
uv run python -m bench.experiments --out results/rerun                  # tout relancer
```

Les mesures utilisées pour l'article sont dans `results/raw/` (voir son README : format,
environnement, bruit de mesure).

### Calibration du modèle de coût (`analysis/calibrate.py`)

Le modèle de coût prédit la latence moyenne d'un workload par Σ pᵢ·tᵢ, où tᵢ est la latence
moyenne de l'opération i exécutée **seule**, par modèle et par cardinalité. Un run de calibration
= une opération, un modèle, une cardinalité, une répétition :

- warm-up identique pour tous les runs (écritures comprises) : 500 lectures tirées uniformément
  parmi les lectures de `READS`, depuis la graine de la répétition, non mesurées ;
- 1 000 opérations mesurées (`--n`), toutes de la même opération ; répétition r = graine 41 + r ;
- base de travail restaurée avant **chaque** run (lectures comprises), write concern `w:1`,
  chaque écriture vérifiée (exactement un document modifié).

Même boucle que `bench/experiments.py` (cardinalité → répétition → opération → modèle, ordre
des modèles alterné), mêmes options (`--resume`, `--dry-run`, …). Par défaut : 3 modèles
× 3 cardinalités × 8 opérations × 5 répétitions = 360 runs.

Sorties dans `results/calibration/` :

| Chemin | Contenu |
| --- | --- |
| `raw/card<C>/<operation>/<model>_rep<r>.csv.gz` / `.json` | un run (contrat 3, expérience `CAL`, workload `only_<operation>`, `write_pct` 100 ou 0) |
| `raw/runs.csv`, `raw/environment.json` | résumés des runs, machine et versions |
| `unit_costs.csv` | une ligne par (cardinalité, modèle, opération) : moyenne, médiane, P95, P99 (ms) sur toutes les opérations mesurées, écart-type des moyennes par répétition (vide avec une seule répétition), nombre de répétitions et d'opérations, nombre moyen de requêtes |

Juste après, dans la même session, des **ancres** rejouent les 5 scénarios à C = 50 pour
E et R, à comparer avec `results/raw/` (dérive entre sessions) :

```bash
uv run python -m analysis.calibrate --dry-run        # liste les 360 runs
uv run python -m analysis.calibrate                  # calibration
uv run python -m bench.experiments --cardinalities 50 --experiments S \
    --models embedding referencing --out results/calibration/anchors   # ancres (50 runs)
```

### Statistiques des requêtes (`bench/query_stats.py`)

Explique les écarts de latence par ce que fait MongoDB, lu dans le profiler (niveau 2).
Pour chaque cardinalité, modèle et opération : restauration de la base de travail, puis
200 opérations de ce seul type (graine 42, sans warm-up) profilées. Le script vérifie que
le nombre d'entrées de `system.profile` égale le `n_queries` du modèle (sinon il s'arrête) ;
les `getMore` (suite d'un curseur au-delà de 101 documents) sont comptés à part. Aucun temps
n'est mesuré : le surcoût du profiler est sans effet.

```bash
uv run python -m bench.query_stats                          # 3 modèles × cardinalités 5, 50, 500
uv run python -m bench.query_stats --cardinalities 50 --n 50 --out /tmp/qs.csv
```

Sortie `results/query_stats.csv`, une ligne par (cardinalité, modèle, opération), moyennes par
opération applicative : commandes, `getMore`, documents et clés d'index examinés, documents
renvoyés, octets de réponse, plans distincts (`planSummary`), version de MongoDB. La taille de
réponse est vide quand l'opération contient un `update` (le profiler ne la donne pas).

## Partie P3 – Analyse

### Latences observées (`analysis/observed.py`)

Agrège les runs mixtes des trois sources (`results/raw/` = session 1, `results/session2/`,
`results/calibration/anchors/`) dans `results/analysis/`, l'entrée commune de l'analyse :

| Fichier | Contenu |
|---|---|
| `observed_runs.csv` | une ligne par run : latence moyenne (moyenne de `latency_ms`, la même grandeur que les tᵢ), P50, P95, P99, débit, requêtes par opération |
| `observed_ops.csv` | une ligne par (run, opération) : nombre et latence moyenne |
| `observed.csv` | une ligne par (source, cardinalité, workload, modèle) : moyenne sur les 5 répétitions, écart-type et CV, P95/P99/débit moyens, `duplicate_of` |

`duplicate_of` nomme le workload aux fréquences identiques, mesuré dans la même source pour le
même modèle et la même cardinalité, qui est compté à sa place dans les métriques agrégées
(`crm_w15`, `crm_to_consultation_00` → `crm` ; `crm_to_consultation_10` → `consultation` ;
pour H, `crm_r4_to_r5_00` → `crm`). Le script échoue si un run n'a pas ses 10 000 opérations ou
une configuration ses 5 répétitions.

```bash
uv run python -m analysis.observed     # ~15 s
```
