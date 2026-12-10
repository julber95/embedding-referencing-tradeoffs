"""Load a generated dataset into MongoDB, for one or more models.

Each model gets its own database: <prefix>_<model>_card<C> (e.g. nosql_embedding_card50).

Usage:
    uv run python scripts/load.py --cardinality 50                      # embedding + referencing
    uv run python scripts/load.py --cardinality 50 --models embedding
    MONGO_URI=mongodb://localhost:27017 uv run python scripts/load.py --cardinality 5
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from pymongo import MongoClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models import MODELS  # noqa: E402


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def db_name(prefix, model, cardinality):
    return f"{prefix}_{model}_card{cardinality}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cardinality", type=int, required=True)
    p.add_argument("--models", nargs="+", default=["embedding", "referencing"])
    p.add_argument("--data", type=Path, default=ROOT / "data" / "out")
    p.add_argument("--prefix", default="nosql")
    args = p.parse_args()

    folder = args.data / f"card{args.cardinality}"
    customers = read_jsonl(folder / "customers.jsonl")
    orders = read_jsonl(folder / "orders.jsonl")
    client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017"))

    for name in args.models:
        db = client[db_name(args.prefix, name, args.cardinality)]
        model = MODELS[name](db)
        t0 = time.perf_counter()
        model.load(customers, orders)
        duration = time.perf_counter() - t0
        stats = model.storage_stats()["total"]
        print(f"{name:12s} loaded in {duration:6.1f} s | {stats['count']:>9,} docs | "
              f"data {stats['size'] / 1e6:8.1f} MB | storage {stats['storageSize'] / 1e6:8.1f} MB | "
              f"indexes {stats['totalIndexSize'] / 1e6:6.1f} MB")


if __name__ == "__main__":
    main()
