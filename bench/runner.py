"""Run one workload on one model and write the measurements (contract 3).

One run = a read-only warm-up (not measured), then the measured sequence.
Each operation is timed on the client side with time.perf_counter(), from the
method call to the return of the complete result (the models return lists /
documents, so cursors are fully consumed). The garbage collector is paused
during the measured part (as timeit does) to avoid its pauses in the latencies.

Outputs, for one run:
    <out>/card<C>/<workload>/<model>_rep<r>.csv.gz   one row per measured operation
    <out>/card<C>/<workload>/<model>_rep<r>.json     run summary (duration, throughput)

The database is NOT restored here: the caller is responsible for the initial state.

    uv run python -m bench.runner --model embedding --cardinality 50 --workload crm --repetition 1
"""
import argparse
import csv
import gc
import gzip
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from pymongo import MongoClient

from models import MODELS

from .sequence import DatasetIndex, Sequence, build_sequence
from .workloads import READS, Workload, load_workloads

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["experiment", "model", "cardinality", "workload", "write_pct",
           "repetition", "operation", "latency_ms", "n_queries"]
WRITE_CONCERN = 1   # w:1, journal not forced (MongoDB default, stated in the article)
# Reads that must find a document: the ids are drawn among existing ones.
MUST_FIND = {"get_customer", "get_order", "get_customer_with_orders"}


class RunError(RuntimeError):
    """The database is not in the expected state (e.g. not restored between runs)."""


def check_result(op, result):
    if op.name in MUST_FIND and result is None:
        raise RunError(f"{op.name}{op.args[:1]} found nothing: is the database loaded?")
    if op.name == "get_customer_orders" and not result:
        raise RunError(f"get_customer_orders({op.args[0]}) is empty: is the database loaded?")
    if op.name not in READS and result != 1:
        raise RunError(f"{op.name}{op.args[:1]} changed {result} document(s) instead of 1: "
                       "was the database restored before the run?")


def execute(model, sequence: Sequence, verify: bool = True):
    """Run the warm-up then the measured sequence.

    Return (measures, duration_s): measures = [(operation, latency_ms, n_queries)].
    The checks on results are made outside the timed region.
    """
    for op in sequence.warmup:
        result = getattr(model, op.name)(*op.args)
        if verify:
            check_result(op, result)

    measures = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        start = time.perf_counter()
        for op in sequence.measured:
            method = getattr(model, op.name)
            model.reset_counter()
            t0 = time.perf_counter()
            result = method(*op.args)
            t1 = time.perf_counter()
            measures.append((op.name, (t1 - t0) * 1000, model.n_queries))
            if verify:
                check_result(op, result)
        duration = time.perf_counter() - start
    finally:
        if gc_was_enabled:
            gc.enable()
    return measures, duration


def run_paths(out: Path, cardinality: int, workload: str, model: str, repetition: int):
    folder = Path(out) / f"card{cardinality}" / workload
    stem = f"{model}_rep{repetition}"
    return folder / f"{stem}.csv.gz", folder / f"{stem}.json"


def run(model, workload: Workload, cardinality: int, repetition: int, index: DatasetIndex,
        out: Path, verify: bool = True) -> dict:
    """Execute one run and write its two output files. Return the summary."""
    if not 1 <= repetition <= len(workload.seeds):
        raise ValueError(f"repetition must be in 1..{len(workload.seeds)}")
    seed = workload.seeds[repetition - 1]
    sequence = build_sequence(workload, seed, index)
    csv_path, json_path = run_paths(out, cardinality, workload.name, model.name, repetition)
    return run_sequence(model, workload, cardinality, repetition, seed, sequence,
                        csv_path, json_path, verify)


def run_sequence(model, workload: Workload, cardinality: int, repetition: int, seed: int,
                 sequence: Sequence, csv_path: Path, json_path: Path, verify: bool = True) -> dict:
    """Execute a prebuilt sequence and write the CSV (contract 3) and JSON summary to the
    given paths. `workload` only labels the rows (experiment, name, write_pct). Return the summary."""
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    measures, duration = execute(model, sequence, verify)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fixed = [workload.experiment, model.name, cardinality, workload.name, workload.write_pct, repetition]
    with gzip.open(csv_path, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for name, latency_ms, n_queries in measures:
            w.writerow(fixed + [name, f"{latency_ms:.4f}", n_queries])

    summary = {
        "experiment": workload.experiment, "model": model.name, "cardinality": cardinality,
        "workload": workload.name, "write_pct": workload.write_pct, "repetition": repetition,
        "seed": seed, "n_operations": len(measures), "warmup": len(sequence.warmup),
        "duration_s": round(duration, 6),
        "throughput_ops_s": round(len(measures) / duration, 3),
        "write_concern": f"w:{WRITE_CONCERN}", "started_at": started_at,
    }
    json_path.write_text(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--cardinality", type=int, required=True)
    p.add_argument("--workload", required=True)
    p.add_argument("--repetition", type=int, required=True, help="1..5, selects the seed")
    p.add_argument("--workloads-file", type=Path, default=ROOT / "workloads.yaml")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "out")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "raw")
    p.add_argument("--prefix", default="nosql")
    args = p.parse_args()

    workloads = load_workloads(args.workloads_file)
    if args.workload not in workloads:
        raise SystemExit(f"unknown workload {args.workload!r}; available: {', '.join(workloads)}")
    index = DatasetIndex.from_folder(args.data / f"card{args.cardinality}")
    if args.model == "fake":
        model, verify = MODELS["fake"](), False
    else:
        client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017"), w=WRITE_CONCERN)
        model = MODELS[args.model](client[f"{args.prefix}_{args.model}_card{args.cardinality}"])
        verify = True
    summary = run(model, workloads[args.workload], args.cardinality, args.repetition,
                  index, args.out, verify)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
