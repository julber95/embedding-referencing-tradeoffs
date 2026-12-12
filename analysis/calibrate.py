"""Calibration of the cost model: mean latency t_i of each operation measured ALONE.

The cost model predicts a workload's mean latency as sum_i p_i * t_i, where t_i is
the latency of operation i run alone, per model and cardinality. One calibration run =
one operation, one model, one cardinality, one repetition:
- warm-up (not measured): `--warmup` reads drawn uniformly over bench.workloads.READS,
  from the repetition's seed. It is the SAME for every operation (writes included) and
  every model: read-only, so it never modifies the database;
- measured part: `--n` calls of the operation (bench.sequence.build_sequence on a
  workload with frequency 1 for that operation), seed 41 + repetition;
- the working database is restored from its reference before EVERY run (reads too),
  so that all runs start from the same state; write concern w:1; every result is
  checked (a write must change exactly one document).

Loop order as bench/experiments.py: cardinality, repetition, operation, then the models
(as given for odd repetitions, reversed for even ones).

Outputs (in --out, default results/calibration/):
    raw/card<C>/<operation>/<model>_rep<r>.csv.gz / .json   one pair per run (contract 3,
        experiment "CAL", workload "only_<operation>", write_pct 100 or 0)
    raw/runs.csv            one line per run (the JSON summaries)
    raw/environment.json    machine, versions, MongoDB settings, git commit
    unit_costs.csv          one row per (cardinality, model, operation), from every run in raw/

    uv run python -m analysis.calibrate --dry-run          # list the runs
    uv run python -m analysis.calibrate                    # everything
"""
import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
from pymongo import MongoClient

from bench.experiments import collect, environment, plan
from bench.restore import ensure_reference, restore
from bench.runner import WRITE_CONCERN, run_paths, run_sequence
from bench.sequence import DatasetIndex, Sequence, build_sequence
from bench.workloads import OPERATIONS, READS, Workload
from models import MODELS

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "CAL"
SEED_OFFSET = 41   # repetition r -> seed 41 + r (42 to 46), as in workloads.yaml
UNIT_COST_COLUMNS = ["cardinality", "model", "operation", "mean_ms", "median_ms", "p95_ms",
                     "p99_ms", "std_rep_mean_ms", "n_repetitions", "n_ops", "mean_n_queries"]


def seed_of(repetition: int) -> int:
    if repetition < 1:
        raise ValueError(f"repetition must be >= 1, got {repetition}")
    return SEED_OFFSET + repetition


def single_op_workload(operation: str, n: int, seed: int) -> Workload:
    """Frequency 1 for `operation`, 0 elsewhere, no warm-up (it is built separately)."""
    if operation not in OPERATIONS:
        raise ValueError(f"unknown operation {operation!r}")
    ops = {op: 1.0 if op == operation else 0.0 for op in OPERATIONS}
    return Workload(f"only_{operation}", EXPERIMENT, ops, n_operations=n, warmup=0, seeds=(seed,))


def warmup_workload(n_warmup: int, seed: int) -> Workload:
    """Uniform over the reads, nothing measured: only its .warmup is used."""
    ops = {op: 1 / len(READS) if op in READS else 0.0 for op in OPERATIONS}
    return Workload("calibration_warmup", EXPERIMENT, ops, n_operations=0, warmup=n_warmup, seeds=(seed,))


def calibration_sequence(operation: str, seed: int, index: DatasetIndex, n: int, n_warmup: int) -> Sequence:
    measured = build_sequence(single_op_workload(operation, n, seed), seed, index).measured
    warmup = build_sequence(warmup_workload(n_warmup, seed), seed, index).warmup
    return Sequence(warmup=warmup, measured=measured)


def calibration_paths(out: Path, cardinality: int, operation: str, model: str, repetition: int):
    return run_paths(Path(out) / "raw", cardinality, operation, model, repetition)


def calibration_run(model, operation: str, cardinality: int, repetition: int, index: DatasetIndex,
                    n: int, n_warmup: int, out: Path) -> dict:
    """One run on a database already in its initial state; writes the CSV and JSON summary."""
    seed = seed_of(repetition)
    sequence = calibration_sequence(operation, seed, index, n, n_warmup)
    csv_path, json_path = calibration_paths(out, cardinality, operation, model.name, repetition)
    return run_sequence(model, single_op_workload(operation, n, seed), cardinality, repetition,
                        seed, sequence, csv_path, json_path, verify=True)


def pending_runs(runs, out: Path, resume: bool):
    """Split the plan into (todo, existing); refuse existing outputs unless resume."""
    todo, existing = [], []
    for r in runs:
        card, rep, op, m = r
        done = all(f.exists() for f in calibration_paths(out, card, op, m, rep))
        (existing if done else todo).append(r)
    if existing and not resume:
        raise SystemExit(f"{len(existing)} calibration runs already have outputs in {out}: "
                         "use --resume to skip them, or another --out")
    return todo, existing


def unit_costs(raw: Path) -> pd.DataFrame:
    """One row per (cardinality, model, operation) from every run CSV under `raw`."""
    files = sorted(Path(raw).glob("card*/*/*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"no calibration run in {raw}")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    unknown = set(df["operation"]) - set(OPERATIONS)
    if unknown:
        raise ValueError(f"unknown operations in {raw}: {sorted(unknown)}")
    keys = ["cardinality", "model", "operation"]
    lat = df.groupby(keys)["latency_ms"]
    table = pd.DataFrame({
        "mean_ms": lat.mean(),
        "median_ms": lat.median(),
        "p95_ms": lat.quantile(0.95),
        "p99_ms": lat.quantile(0.99),
        # sample std (ddof=1) of the per-repetition means: NaN with a single repetition
        "std_rep_mean_ms": df.groupby(keys + ["repetition"])["latency_ms"].mean().groupby(keys).std(),
        "n_repetitions": df.groupby(keys)["repetition"].nunique(),
        "n_ops": lat.size(),
        "mean_n_queries": df.groupby(keys)["n_queries"].mean(),
    }).reset_index()
    table["op_order"] = table["operation"].map(OPERATIONS.index)
    table = table.sort_values(["cardinality", "model", "op_order"]).drop(columns="op_order")
    return table[UNIT_COST_COLUMNS].reset_index(drop=True)


def write_unit_costs(out: Path) -> Path:
    path = Path(out) / "unit_costs.csv"
    unit_costs(Path(out) / "raw").to_csv(path, index=False, float_format="%.4f")
    return path


def calibrate(client, todo, models, n: int, n_warmup: int, data: Path, out: Path, prefix: str):
    """Execute the runs of `todo` (restore before each), then write runs.csv and unit_costs.csv."""
    raw = Path(out) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "environment.json").write_text(json.dumps(environment(client), indent=2))

    t_start, index, index_card = time.perf_counter(), None, None
    for i, (card, rep, op, m) in enumerate(todo, 1):
        if card != index_card:
            folder = Path(data) / f"card{card}"
            for name in models:
                if ensure_reference(client, name, card, folder, prefix):
                    print(f"reference {name} card{card} loaded", flush=True)
            index, index_card = DatasetIndex.from_folder(folder), card
        t_restore = restore(client, m, card, prefix)
        model = MODELS[m](client[f"{prefix}_{m}_card{card}"])
        s = calibration_run(model, op, card, rep, index, n, n_warmup, out)
        elapsed = time.perf_counter() - t_start
        eta = elapsed / i * (len(todo) - i)
        print(f"[{i}/{len(todo)}] card{card} rep{rep} {op:<26} {m:<12} "
              f"{1000 * s['duration_s'] / s['n_operations']:7.3f} ms/op  restore {t_restore:4.1f} s  "
              f"ETA {eta / 60:5.1f} min", flush=True)
    collect(raw)
    path = write_unit_costs(out)
    print(f"done in {(time.perf_counter() - t_start) / 60:.1f} min -> {path}")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cardinalities", type=int, nargs="+", default=[5, 50, 500])
    p.add_argument("--models", nargs="+", default=["embedding", "referencing", "hybrid"],
                   choices=sorted(m for m in MODELS if m != "fake"))
    p.add_argument("--operations", nargs="+", default=list(OPERATIONS), choices=list(OPERATIONS))
    p.add_argument("--repetitions", type=int, nargs="+", default=[1, 2, 3, 4, 5],
                   help="repetition r uses seed 41 + r")
    p.add_argument("--n", type=int, default=1000, help="measured operations per run")
    p.add_argument("--warmup", type=int, default=500, help="unmeasured uniform reads before each run")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "out")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "calibration")
    p.add_argument("--prefix", default="nosql")
    p.add_argument("--resume", action="store_true", help="skip runs whose outputs already exist")
    p.add_argument("--dry-run", action="store_true", help="print the runs without executing them")
    args = p.parse_args()
    for rep in args.repetitions:
        seed_of(rep)
    if args.n < 1 or args.warmup < 0:
        raise SystemExit("--n must be >= 1 and --warmup >= 0")

    runs = plan(args.cardinalities, args.repetitions, args.operations, args.models)
    todo, existing = pending_runs(runs, args.out, args.resume)
    print(f"{len(runs)} calibration runs planned, {len(existing)} already done, {len(todo)} to execute")
    if args.dry_run:
        for card, rep, op, m in todo:
            print(f"card{card} rep{rep} {op:<26} {m}")
        return
    client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017"), w=WRITE_CONCERN)
    calibrate(client, todo, args.models, args.n, args.warmup, args.data, args.out, args.prefix)


if __name__ == "__main__":
    main()
