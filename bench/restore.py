"""Restore a model's database to its initial state before each measured run.

Each (model, cardinality) has two databases:
    nosql_<model>_card<C>_ref   reference copy, loaded once from data/out/, never modified
    nosql_<model>_card<C>       working copy, used by the runs
restore() copies every collection of the reference into the working copy on the
server side with $out (no data goes through Python), then recreates the model's
indexes (a no-op when $out kept those of the existing collection), and forces a
checkpoint (fsync) so that no write of the copy is still pending when the run starts.
Every run therefore starts from the same documents with the same physical layout.

The reference holds a marker document (collection _reference) with the metadata
of the dataset it was loaded from; it is reloaded if that metadata changes.

    uv run python -m bench.restore --models embedding referencing --cardinality 50
    (prepares the references if needed, restores, and prints the time taken)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from pymongo import MongoClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from load import db_name, read_jsonl  # noqa: E402

from models import MODELS  # noqa: E402

MARKER = "_reference"


def reference_name(prefix: str, model: str, cardinality: int) -> str:
    return db_name(prefix, model, cardinality) + "_ref"


def dataset_meta(folder: Path) -> dict:
    return json.loads((Path(folder) / "meta.json").read_text(encoding="utf-8"))


def ensure_reference(client, model_name: str, cardinality: int, folder: Path,
                     prefix: str = "nosql") -> bool:
    """Load the reference database if it is missing or built from other data.

    Return True if it was (re)loaded.
    """
    meta = dataset_meta(folder)
    ref_db = client[reference_name(prefix, model_name, cardinality)]
    marker = ref_db[MARKER].find_one({"_id": "dataset"}, {"_id": 0})
    if marker == {"model": model_name, "meta": meta}:
        return False
    ref_db[MARKER].drop()   # marker written last: an interrupted load is detected
    customers = read_jsonl(Path(folder) / "customers.jsonl")
    orders = read_jsonl(Path(folder) / "orders.jsonl")
    MODELS[model_name](ref_db).load(customers, orders)
    ref_db[MARKER].insert_one({"_id": "dataset", "model": model_name, "meta": meta})
    return True


def restore(client, model_name: str, cardinality: int, prefix: str = "nosql") -> float:
    """Replace the working database by a copy of the reference. Return the time taken (s)."""
    ref_db = client[reference_name(prefix, model_name, cardinality)]
    target_name = db_name(prefix, model_name, cardinality)
    if ref_db[MARKER].find_one({"_id": "dataset"}) is None:
        raise RuntimeError(f"reference {ref_db.name} is not loaded: call ensure_reference first")
    model = MODELS[model_name](client[target_name])

    t0 = time.perf_counter()
    for coll in model.collections:
        ref_db[coll].aggregate([{"$out": {"db": target_name, "coll": coll}}])
    model.create_indexes()
    duration = time.perf_counter() - t0

    for coll in model.collections:
        expected = ref_db[coll].estimated_document_count()
        found = model.db[coll].estimated_document_count()
        if found != expected:
            raise RuntimeError(f"restore of {target_name}.{coll}: {found} documents instead of {expected}")
    # Force a checkpoint: the copied data is flushed to disk now, instead of in the
    # background during the measured run (pilot: less variance, ~0.15 s per restore).
    client.admin.command("fsync")
    return duration


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cardinality", type=int, required=True)
    p.add_argument("--models", nargs="+", default=["embedding", "referencing"])
    p.add_argument("--data", type=Path, default=ROOT / "data" / "out")
    p.add_argument("--prefix", default="nosql")
    p.add_argument("--repeat", type=int, default=1, help="number of restores (to time them)")
    args = p.parse_args()

    client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017"))
    folder = args.data / f"card{args.cardinality}"
    for name in args.models:
        t0 = time.perf_counter()
        if ensure_reference(client, name, args.cardinality, folder, args.prefix):
            print(f"{name:12s} reference loaded in {time.perf_counter() - t0:6.1f} s")
        times = [restore(client, name, args.cardinality, args.prefix) for _ in range(args.repeat)]
        print(f"{name:12s} card{args.cardinality}: restore " + ", ".join(f"{t:.2f}" for t in times) + " s")


if __name__ == "__main__":
    main()
