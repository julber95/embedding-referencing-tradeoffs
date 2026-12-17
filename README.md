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
- Une commande fait environ 760 octets. À cardinalité 500, le plus gros client (997 commandes)
  pèse environ 0,73 Mo (725,6 Ko), bien sous la limite de 16 Mo d'un document MongoDB.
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
Les valeurs de l'article ont été relevées juste après le chargement (MongoDB 7.0.48, second poste) :
après des restaurations (`$out`), `storageSize` change, donc relancer le script sur des bases déjà
utilisées par le banc d'essai ne redonne pas exactement le même tableau.

### État

- [x] Lancer les tests contre le vrai MongoDB (`MONGO_URI=...`).
- [x] Modèle hybride (bonus) : *subset pattern*.
- [x] Tableau de taille et de duplication par modèle et par cardinalité, pour l'article.
- [x] Rédaction de la partie « données et modèles » de l'article.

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

### Évaluation du modèle de coût (`analysis/evaluate.py`)

Confronte le modèle de coût et des règles simples de choix du modèle aux latences observées
(`results/analysis/observed.csv`). Le modèle de coût prédit la latence moyenne d'un workload par
Σ pᵢ·tᵢ (pᵢ de `workloads.yaml`, tᵢ = `mean_ms` de `results/calibration/unit_costs.csv`) ; une
opération de fréquence non nulle sans tᵢ fait échouer le script.

Ensembles d'évaluation (le script échoue si un ensemble n'a pas son nombre de configurations ou
s'il manque un modèle pour une configuration) :

| Ensemble | Données | Configurations |
|---|---|---|
| `ER` (principal) | session 1, E et R, expériences S, A, B, sans les workloads dupliqués | 24 workloads × 3 cardinalités = 72 |
| `C3` (principal) | session 2, trajectoire C, E, R et H (même session pour les trois modèles) | 11 × 3 = 33 |
| `H_SAB` (secondaire, approché) | H de la session 2 (S, A, B, sans doublons) face à E et R de la session 1 | 72 |

Pour `H_SAB`, la latence observée de H (moyenne et écart-type) est multipliée par le facteur de
dérive f = moyenne, sur les 10 configurations d'ancrage (5 scénarios × E, R à C = 50), de
session 1 / ancres (f ≈ 1,06, dans `session_drift.json`). f n'est mesuré qu'à C = 50 et appliqué
à toutes les cardinalités : c'est une approximation. Les prédictions ne sont pas corrigées.

Méthodes de recommandation, par configuration : toujours E, toujours R (toujours H si l'ensemble
contient H) ; **règle lectures/écritures**, tirée de la seule calibration : par cardinalité et
modèle, droite L(w) = (1 − w)·moyenne des tᵢ de lecture + w·moyenne des tᵢ d'écriture, on
choisit entre E et R celui dont la droite est la plus basse à la part d'écritures w du workload
(point de croisement θ dans `thresholds.csv`) ; **règle cardinalité** : E si C ≤ 50, R sinon ;
**modèle de coût** : le modèle de plus faible Σ pᵢ·tᵢ ; **oracle** : le meilleur modèle observé.

Métriques : une configuration est **décisive** si le deuxième modèle observé est au moins 10 %
plus lent que le meilleur, sinon c'est une égalité. L'**accord** est la part des configurations
décisives où la recommandation est le meilleur modèle observé (les égalités sont comptées à part,
`n_ties`) ; le **regret** = observé(recommandé) / observé(meilleur) − 1 est calculé sur toutes
les configurations (moyenne et maximum, en %). Les points de basculement des trajectoires A, B
(session 1, E/R, toutes les étapes, doublons compris) et C (session 2, E/R/H) sont donnés comme
intervalles [x avant, x après] entre deux étapes consécutives (x = part d'écritures en % pour A,
étape t ∈ [0, 1] pour B et C), pour la préférence observée et prédite, avec un indicateur
d'égalité aux bornes.

Sorties dans `results/analysis/` :

| Fichier | Contenu |
|---|---|
| `predictions.csv` | une ligne par (ensemble, cardinalité, workload, modèle) : x, latence observée (corrigée de f pour H dans `H_SAB`) et prédite, erreur absolue et relative ; `in_metrics` vaut False pour les workloads dupliqués, gardés pour des courbes complètes |
| `recommendations.csv` | une ligne par (ensemble, configuration, méthode) : modèle recommandé, meilleur observé, décisive ou non, regret (%) |
| `metrics.csv` | une ligne par (ensemble, méthode) : configurations, décisives, égalités, accord, regret moyen et maximal (en %) |
| `prediction_errors.csv` | erreur de prédiction par (ensemble, modèle, cardinalité), par (ensemble, modèle) et par ensemble : EAM (ms), erreur relative absolue moyenne et biais (%) |
| `thresholds.csv` | droites lectures/écritures de E et R et point de croisement θ par cardinalité |
| `session_drift.json` | facteur f et ses 10 rapports |
| `tipping.csv` | intervalles de basculement (ou « pas de changement ») par trajectoire, cardinalité et type (observé, prédit) |
| `tab_recommendations.tex`, `tab_prediction_error.tex` | tableaux LaTeX (`booktabs`) de l'article, `tab:recommendations` et `tab:prediction_error` |

```bash
uv run python -m analysis.evaluate     # quelques secondes, après analysis.observed
```

### Figures (`analysis/figures.py`)

Produit les figures de l'article dans `figures/` (PDF vectoriels, largeur d'une colonne ≈ 8,6 cm,
polices incorporées). Chaque modèle garde la même couleur, le même marqueur et la même hachure
dans toutes les figures (E bleu ●, R orange ■, H vert ▲), pour rester lisible imprimé en gris.
Les runs S/A/B de H viennent de la session 2 (≈ 6 % plus rapide que la session 1 où E et R ont
été mesurés) : à côté de E et R, H est dessiné en creux et noté « H (session 2) ». Sur la
trajectoire C, les trois modèles viennent de la session 2.

| Fichier | Contenu |
|---|---|
| `fig_operations.pdf` | coût unitaire tᵢ de chaque opération (R1–R5, W1–W3) pour E, R, H, un panneau par cardinalité, barres d'erreur = écart-type des moyennes des répétitions |
| `fig_scenarios.pdf` | latence moyenne (± écart-type) et P99 des 5 scénarios, par cardinalité |
| `fig_trajectory_A.pdf` | latence observée (traits pleins) et prédite Σ pᵢtᵢ (tirets) selon la part des écritures, E et R ; H (session 2) observé en pointillés |
| `fig_trajectory_B.pdf` | idem selon l'étape t de CRM (0) à Consultation (1) |
| `fig_trajectory_C.pdf` | E, R, H observés et prédits selon l'étape t de CRM (0) à 40 % de R5 au lieu de R4 (1) |
| `fig_pred_vs_obs.pdf` | latence prédite contre observée (ensembles ER et C3, lignes comptées dans les métriques), droite y = x et bande ±10 % |

Les figures 3 à 6 lisent `results/analysis/predictions.csv` (`analysis/evaluate.py`) : le script
échoue si le fichier manque.

```bash
uv run python -m analysis.figures                                   # toutes les figures
uv run python -m analysis.figures --figures operations scenarios    # sans prédictions
```
