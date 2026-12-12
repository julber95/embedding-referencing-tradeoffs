"""What MongoDB does for each application operation, read from the database profiler.

For each cardinality, model and operation of bench.workloads.OPERATIONS:
- the working database is restored from its reference (same initial state each time);
- N operations of that type are built by build_sequence (single-operation workload,
  no warm-up, seed 42), then executed through the model with the profiler at level 2;
- the entries of <db>.system.profile are checked against the model's n_queries and
  summed: per application operation, mean number of commands (find, update,
  insert, findAndModify), of getMore (continuation of a cursor beyond its first
  batch of 101 documents: not counted in n_queries), of documents and index keys
  examined, of documents returned, and of bytes of response, plus the distinct
  plans (planSummary).

No time is measured here, so the profiler's overhead does not matter.

Output: one CSV row per (cardinality, model, operation), default results/query_stats.csv.

    uv run python -m bench.query_stats --cardinalities 50 --n 200
"""
import argparse
import csv
import math
import os
from pathlib import Path

from pymongo import MongoClient

from models import MODELS

from .restore import ensure_reference, restore
from .runner import WRITE_CONCERN, check_result
from .sequence import DatasetIndex, build_sequence
from .workloads import OPERATIONS, Workload, check_operations

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
PROFILE_SIZE = 256 * 1024 * 1024   # capped system.profile: large enough to keep every entry
COLUMNS = ["cardinality", "model", "operation", "n_ops", "seed",
           "commands_per_op", "getmores_per_op",
           "docs_examined_per_op", "keys_examined_per_op", "nreturned_per_op",
           "response_bytes_per_op", "plan_summaries", "mongodb_version"]

# Fields each kind of profiler entry must carry (MongoDB 7.0). A field the profiler
# never writes for that kind counts as 0: an insert examines no document, an update
# returns no document. responseLength is not written for "update" entries (the reply
# of the update command is not attributed to each statement): an operation that
# contains one has no response size (empty cell), rather than an underestimated one.
FIELDS = {
    "query":   {"keysExamined", "docsExamined", "nreturned", "responseLength"},
    "getmore": {"keysExamined", "docsExamined", "nreturned", "responseLength"},
    "update":  {"keysExamined", "docsExamined"},
    "insert":  {"responseLength"},
    "command": {"keysExamined", "docsExamined", "responseLength"},   # findAndModify only
}
METRICS = {"docs_examined": "docsExamined", "keys_examined": "keysExamined",
           "nreturned": "nreturned", "response_bytes": "responseLength"}
PROJECTION = {"_id": 0, "op": 1, "ns": 1, "command.findAndModify": 1, "planSummary": 1,
              **{f: 1 for f in METRICS.values()}}


class ProfileMismatch(RuntimeError):
    """The profiler entries do not match the commands the model says it sent."""


def single_operation(operation: str, n: int) -> Workload:
    """Workload made of `n` operations of one type, without warm-up."""
    ops = check_operations(f"only_{operation}", {op: float(op == operation) for op in OPERATIONS})
    return Workload(f"only_{operation}", "Q", ops, n_operations=n, warmup=0, seeds=(SEED,))


def check_entries(entries: list, n_queries: int, db_name: str, collections) -> None:
    """Every entry must be a known kind on one of the model's collections, and the
    entries other than getMore must be exactly the model's n_queries commands."""
    allowed = {f"{db_name}.{c}" for c in collections}
    for e in entries:
        if e["ns"] not in allowed:
            raise ProfileMismatch(f"unexpected profiler entry on {e['ns']} (op {e['op']})")
        if e["op"] not in FIELDS:
            raise ProfileMismatch(f"unexpected profiler entry of kind {e['op']!r} on {e['ns']}")
        if e["op"] == "command" and "findAndModify" not in e.get("command", {}):
            raise ProfileMismatch(f"unexpected command on {e['ns']} (only findAndModify is expected)")
        missing = FIELDS[e["op"]] - set(e)
        if missing:
            raise ProfileMismatch(f"{e['op']} entry on {e['ns']} without {sorted(missing)}")
    commands = sum(e["op"] != "getmore" for e in entries)
    if commands != n_queries:
        raise ProfileMismatch(f"{db_name}: {commands} commands in system.profile, "
                              f"but the model counted {n_queries}")


def summarize(entries: list, n_ops: int) -> dict:
    """Mean per application operation of each metric, over the `n_ops` operations."""
    res = {"commands_per_op": sum(e["op"] != "getmore" for e in entries) / n_ops,
           "getmores_per_op": sum(e["op"] == "getmore" for e in entries) / n_ops}
    for name, field in METRICS.items():
        if field == "responseLength" and any(field not in FIELDS[e["op"]] for e in entries):
            res[f"{name}_per_op"] = math.nan
        else:
            res[f"{name}_per_op"] = sum(e[field] for e in entries if field in FIELDS[e["op"]]) / n_ops
    res["plan_summaries"] = "; ".join(sorted({e["planSummary"] for e in entries if "planSummary" in e}))
    return res


def profile_operations(model, ops: list) -> list:
    """Execute `ops` through the model with the profiler at level 2.

    Return the profiler entries, checked against the model's n_queries.
    """
    db = model.db
    db.command("profile", 0)
    db["system.profile"].drop()
    db.create_collection("system.profile", capped=True, size=PROFILE_SIZE)
    model.reset_counter()
    db.command("profile", 2)
    try:
        for op in ops:
            check_result(op, getattr(model, op.name)(*op.args))
    finally:
        db.command("profile", 0)
    entries = list(db["system.profile"].find({}, PROJECTION).sort("ts", 1))
    check_entries(entries, model.n_queries, db.name, model.collections)
    return entries


def measure(client, model_name: str, cardinality: int, operation: str, n: int,
            index: DatasetIndex, prefix: str) -> dict:
    """Restore the working database, then profile `n` operations of one type."""
    restore(client, model_name, cardinality, prefix)
    model = MODELS[model_name](client[f"{prefix}_{model_name}_card{cardinality}"])
    ops = build_sequence(single_operation(operation, n), SEED, index).measured
    entries = profile_operations(model, ops)
    return {"cardinality": cardinality, "model": model_name, "operation": operation,
            "n_ops": n, "seed": SEED, **summarize(entries, n)}


def write_csv(rows: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if isinstance(v, float) and math.isnan(v) else v for k, v in r.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cardinalities", type=int, nargs="+", default=[5, 50, 500])
    p.add_argument("--models", nargs="+", default=["embedding", "referencing", "hybrid"],
                   choices=sorted(m for m in MODELS if m != "fake"))
    p.add_argument("--n", type=int, default=200, help="operations profiled per operation type")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "out")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "query_stats.csv")
    p.add_argument("--prefix", default="nosql")
    args = p.parse_args()

    client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017"), w=WRITE_CONCERN)
    version = client.server_info()["version"]
    print(f"MongoDB {version} at {client.address[0]}:{client.address[1]}")
    rows = []
    for card in args.cardinalities:
        folder = args.data / f"card{card}"
        index = DatasetIndex.from_folder(folder)
        for name in args.models:
            if ensure_reference(client, name, card, folder, args.prefix):
                print(f"reference {name} card{card} loaded", flush=True)
            for operation in OPERATIONS:
                r = measure(client, name, card, operation, args.n, index, args.prefix)
                r["mongodb_version"] = version
                rows.append(r)
                print(f"card{card:<4} {name:<12} {operation:<25} cmd {r['commands_per_op']:5.2f}  "
                      f"getMore {r['getmores_per_op']:5.2f}  docs {r['docs_examined_per_op']:8.1f}  "
                      f"keys {r['keys_examined_per_op']:8.1f}  ret {r['nreturned_per_op']:8.1f}  "
                      f"bytes {r['response_bytes_per_op']:10.0f}  {r['plan_summaries']}", flush=True)
    write_csv(rows, args.out)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
