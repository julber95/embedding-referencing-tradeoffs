"""Observed latencies of the mixed-workload runs, the common input of the P3 analysis.

Reads every run of the three sources (contract 3 CSVs and their JSON summaries):
    session1   results/raw/                    E, R on S, A, B (810 runs)
    session2   results/session2/               H on S, A, B; E, R, H on C (900 runs)
    anchors    results/calibration/anchors/    E, R on S at C = 50 (50 runs)

The observed latency of a run is the mean of its `latency_ms` (the same quantity as the
calibrated unit costs t_i); the throughput comes from the JSON summary. Every run must
have its N_OPS measured operations and every configuration its 5 repetitions, otherwise
the script fails.

Outputs (in --out, default results/analysis/):
    observed_runs.csv   one row per run: mean, P50, P95, P99, throughput, n_queries
    observed_ops.csv    one row per (run, operation): count and mean latency
    observed.csv        one row per (source, cardinality, workload, model): mean over the
                        repetitions, std and CV of the run means, mean P95/P99/throughput,
                        and `duplicate_of`: the workload with identical frequencies, run for
                        the same source, cardinality and model, that is counted instead of
                        this one in aggregated metrics (empty if none)

    uv run python -m analysis.observed
"""
import argparse
import glob
import json
from pathlib import Path

import pandas as pd

from bench.workloads import load_workloads

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "session1": ROOT / "results" / "raw",
    "session2": ROOT / "results" / "session2",
    "anchors": ROOT / "results" / "calibration" / "anchors",
}
N_OPS = 10_000
N_REPETITIONS = 5
KEYS = ["source", "cardinality", "workload", "model"]
EXPERIMENT_ORDER = ["S", "A", "B", "C"]


def read_run(source: str, csv_path: str) -> tuple[dict, pd.DataFrame]:
    ops = pd.read_csv(csv_path)
    summary = json.loads(Path(csv_path.removesuffix(".csv.gz") + ".json").read_text())
    if len(ops) != N_OPS or summary["n_operations"] != N_OPS:
        raise ValueError(f"{csv_path}: {len(ops)} operations, expected {N_OPS}")
    for col in ("experiment", "model", "cardinality", "workload", "repetition"):
        if ops[col].nunique() != 1 or ops[col].iloc[0] != summary[col]:
            raise ValueError(f"{csv_path}: column {col} does not match its JSON summary")
    lat = ops["latency_ms"]
    run = {
        "source": source, **{k: summary[k] for k in
                             ("experiment", "cardinality", "workload", "model", "write_pct", "repetition", "seed")},
        "mean_ms": lat.mean(), "p50_ms": lat.quantile(0.50), "p95_ms": lat.quantile(0.95),
        "p99_ms": lat.quantile(0.99), "throughput_ops_s": summary["throughput_ops_s"],
        "mean_n_queries": ops["n_queries"].mean(), "started_at": summary["started_at"],
    }
    per_op = (ops.groupby("operation").agg(n=("latency_ms", "size"), mean_ms=("latency_ms", "mean"),
                                           mean_n_queries=("n_queries", "mean")).reset_index())
    for k in ("source", "experiment", "cardinality", "workload", "model", "repetition"):
        per_op.insert(0, k, run[k])
    return run, per_op


def read_source(source: str, folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    files = sorted(glob.glob(str(folder / "card*" / "*" / "*.csv.gz")))
    if not files:
        raise FileNotFoundError(f"no run in {folder}")
    runs, ops = zip(*(read_run(source, f) for f in files))
    return pd.DataFrame(runs), pd.concat(ops, ignore_index=True)


def duplicates(workloads: dict) -> dict[str, str]:
    """Workload -> the first workload (in workloads.yaml order) with identical frequencies."""
    first, dup = {}, {}
    for name, w in workloads.items():
        key = tuple(sorted(w.operations.items()))
        if key in first:
            dup[name] = first[key]
        else:
            first[key] = name
    return dup


def aggregate(runs: pd.DataFrame, workloads: dict) -> pd.DataFrame:
    g = runs.groupby(KEYS)
    sizes = g.size()
    if (sizes != N_REPETITIONS).any():
        raise ValueError(f"configurations without {N_REPETITIONS} repetitions:\n{sizes[sizes != N_REPETITIONS]}")
    if (g["repetition"].nunique() != N_REPETITIONS).any():
        raise ValueError("a configuration has a repeated repetition number")
    out = g.agg(experiment=("experiment", "first"), write_pct=("write_pct", "first"),
                n_repetitions=("repetition", "size"), mean_ms=("mean_ms", "mean"),
                std_ms=("mean_ms", "std"), p50_ms=("p50_ms", "mean"), p95_ms=("p95_ms", "mean"),
                p99_ms=("p99_ms", "mean"), throughput_ops_s=("throughput_ops_s", "mean"),
                mean_n_queries=("mean_n_queries", "mean")).reset_index()
    out["cv"] = out["std_ms"] / out["mean_ms"]
    unknown = set(out["workload"]) - set(workloads)
    if unknown:
        raise ValueError(f"workloads not in workloads.yaml: {sorted(unknown)}")
    dup = duplicates(workloads)
    present = set(zip(out["source"], out["cardinality"], out["model"], out["workload"]))
    out["duplicate_of"] = [
        dup[w] if w in dup and (s, c, m, dup[w]) in present else ""
        for s, c, m, w in zip(out["source"], out["cardinality"], out["model"], out["workload"])]
    order = {name: i for i, name in enumerate(workloads)}
    out["_w"] = out["workload"].map(order)
    out["_e"] = out["experiment"].map(EXPERIMENT_ORDER.index)
    out = out.sort_values(["source", "cardinality", "_e", "_w", "model"]).drop(columns=["_w", "_e"])
    cols = ["source", "experiment", "cardinality", "workload", "model", "write_pct", "duplicate_of",
            "n_repetitions", "mean_ms", "std_ms", "cv", "p50_ms", "p95_ms", "p99_ms",
            "throughput_ops_s", "mean_n_queries"]
    return out[cols].reset_index(drop=True)


def build(sources: dict[str, Path], workloads: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    parts = [read_source(s, folder) for s, folder in sources.items()]
    runs = pd.concat([p[0] for p in parts], ignore_index=True)
    ops = pd.concat([p[1] for p in parts], ignore_index=True)
    return runs, ops, aggregate(runs, workloads)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "analysis")
    args = parser.parse_args()
    runs, ops, observed = build(SOURCES, load_workloads())
    args.out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.out / "observed_runs.csv", index=False, float_format="%.6g")
    ops.to_csv(args.out / "observed_ops.csv", index=False, float_format="%.6g")
    observed.to_csv(args.out / "observed.csv", index=False, float_format="%.6g")
    print(f"{len(runs)} runs, {len(observed)} configurations -> {args.out}")
    print(observed.groupby(["source", "model"]).size().to_string())


if __name__ == "__main__":
    main()
