"""Charge un jeu de données généré dans MongoDB, pour un ou plusieurs modèles.

Chaque modèle a sa propre base : <prefixe>_<modele>_card<C> (ex. nosql_embedding_card50).

Usage :
    python scripts/load.py --cardinalite 50                       # embedding + referencing
    python scripts/load.py --cardinalite 50 --modeles embedding
    MONGO_URI=mongodb://localhost:27017 python scripts/load.py --cardinalite 5
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from pymongo import MongoClient

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from models import MODELES  # noqa: E402


def lire_jsonl(chemin: Path):
    with chemin.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def nom_base(prefixe, modele, cardinalite):
    return f"{prefixe}_{modele}_card{cardinalite}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cardinalite", type=int, required=True)
    p.add_argument("--modeles", nargs="+", default=["embedding", "referencing"])
    p.add_argument("--data", type=Path, default=RACINE / "data" / "out")
    p.add_argument("--prefixe", default="nosql")
    args = p.parse_args()

    dossier = args.data / f"card{args.cardinalite}"
    clients = lire_jsonl(dossier / "clients.jsonl")
    commandes = lire_jsonl(dossier / "commandes.jsonl")
    client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017"))

    for nom in args.modeles:
        db = client[nom_base(args.prefixe, nom, args.cardinalite)]
        modele = MODELES[nom](db)
        t0 = time.perf_counter()
        modele.charger(clients, commandes)
        duree = time.perf_counter() - t0
        stats = modele.stats_stockage()["total"]
        print(f"{nom:12s} chargé en {duree:6.1f} s | {stats['count']:>9,} docs | "
              f"données {stats['size'] / 1e6:8.1f} Mo | stockage {stats['storageSize'] / 1e6:8.1f} Mo | "
              f"index {stats['totalIndexSize'] / 1e6:6.1f} Mo")


if __name__ == "__main__":
    main()
