# Projet NoSQL – Embedding vs referencing

## Mise en route

```bash
uv sync
docker compose up -d                 # MongoDB 7, 4 Go de mémoire
bash scripts/generate_all.sh         # 3 jeux de données (cardinalité 5, 50, 500)
uv run python scripts/load.py --cardinality 50
MONGO_URI=mongodb://localhost:27017 uv run pytest tests/
```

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

| | Embedding | Referencing |
| --- | --- | --- |
| Collections | `customers` (commandes dans le tableau `orders`) | `customers`, `orders` |
| Index | `orders._id` | `{customer_id: 1, _id: 1}` |
| Lire un client | 1 requête, projection sans les commandes | 1 requête |
| Lire les commandes d'un client | 1 requête | 1 requête (index composé) |
| Fiche client + commandes | 1 requête | 2 requêtes |
| Lire une commande | 1 requête, projection `$elemMatch` | 1 requête |
| Modifier une commande | `$set` sur `orders.$.status` | `$set` sur la commande |
| Ajouter une commande | `$push` : le document client grossit | `insert_one` |

Toutes les méthodes renvoient les **mêmes structures** dans les deux modèles (contrat 1,
voir `models/base.py`). Chaque modèle compte ses requêtes dans `n_queries`.
`FakeModel` permet de développer le runner sans base.

```python
from pymongo import MongoClient
from models import EmbeddingModel
m = EmbeddingModel(MongoClient()["nosql_embedding_card50"])
m.get_customer_orders(42)
m.storage_stats()   # size, storageSize, totalIndexSize, count
```

### Tests (`tests/test_equivalence.py`)

Sur 100 identifiants tirés au hasard, avant et après 100 séries d'écritures identiques,
les deux modèles doivent renvoyer exactement les mêmes données. Sans `MONGO_URI`, les tests
tournent sur une base simulée (mongomock) ; le test de `storage_stats` demande un vrai MongoDB.

### Reste à faire

- [ ] Lancer les tests contre le vrai MongoDB (`MONGO_URI=...`).
- [ ] Modèle hybride (bonus) : *subset pattern*.
- [ ] Tableau de taille et de duplication par modèle et par cardinalité, pour l'article.
