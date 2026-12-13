"""Launch every experiment: cardinalities x repetitions x workloads x models.

Loop order: cardinality, then repetition, then workload; inside, the order of
the models alternates (as given for odd repetitions, reversed for even ones).
Before each run the working database is restored from its reference copy.
An interruption therefore leaves complete repetitions behind; --resume skips
the runs whose output files already exist.

Outputs (in --out, default results/raw/):
    card<C>/<workload>/<model>_rep<r>.csv.gz / .json   one pair per run (bench/runner.py)
    runs.csv            one line per run (the JSON summaries), rewritten at the end
    environment.json    machine, versions, MongoDB settings, git commit

    uv run python -m bench.experiments --dry-run                        # list the runs
    uv run python -m bench.experiments --cardinalities 50 --workloads crm   # pilot
    uv run python -m bench.experiments                                  # everything
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import pymongo
from pymongo import MongoClient

from models import MODELS

from .restore import ensure_reference, restore
from .runner import WRITE_CONCERN, run, run_paths
from .sequence import DatasetIndex
from .workloads import load_workloads

ROOT = Path(__file__).resolve().parents[1]


def plan(cardinalities, repetitions, workloads, models):
    """The ordered list of runs: (cardinality, repetition, workload, model)."""
    runs = []
    for card in cardinalities:
        for rep in repetitions:
            order = list(models) if rep % 2 == 1 else list(reversed(models))
            for w in workloads:
                for m in order:
                    runs.append((card, rep, w, m))
    return runs


def git_commit() -> dict:
    """Commit and whether tracked files differ from it (untracked files, such as a log, are ignored)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def cpu_model() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    raise RuntimeError("CPU model not found in /proc/cpuinfo")


def environment(client) -> dict:
    status = client.admin.command("serverStatus")
    mem_kb = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                  if line.startswith("MemTotal"))
    return {
        "cpu": cpu_model(), "logical_cpus": os.cpu_count(), "ram_gb": round(mem_kb / 1024**2, 1),
        "os": platform.freedesktop_os_release()["PRETTY_NAME"], "kernel": platform.release(),
        "python": platform.python_version(), "pymongo": pymongo.version,
        "mongodb": client.server_info()["version"],
        "wiredtiger_cache_bytes": status["wiredTiger"]["cache"]["maximum bytes configured"],
        "write_concern": f"w:{WRITE_CONCERN}",
        "git": git_commit(),
    }


def collect(out: Path) -> Path:
    """Gather every run summary into runs.csv."""
    summaries = [json.loads(p.read_text()) for p in sorted(Path(out).glob("card*/*/*.json"))]
    path = Path(out) / "runs.csv"
    if summaries:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summaries[0]))
            w.writeheader()
            w.writerows(summaries)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cardinalities", type=int, nargs="+", default=[5, 50, 500])
    p.add_argument("--models", nargs="+", default=["embedding", "referencing"],
                   choices=sorted(m for m in MODELS if m != "fake"))
    p.add_argument("--workloads", nargs="+", help="workload names (default: all)")
    p.add_argument("--experiments", nargs="+", choices=["S", "A", "B", "C"], help="keep only these experiments")
    p.add_argument("--repetitions", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--workloads-file", type=Path, default=ROOT / "workloads.yaml")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "out")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "raw")
    p.add_argument("--prefix", default="nosql")
    p.add_argument("--resume", action="store_true", help="skip runs whose outputs already exist")
    p.add_argument("--dry-run", action="store_true", help="print the runs without executing them")
    args = p.parse_args()

    all_workloads = load_workloads(args.workloads_file)
    names = args.workloads or list(all_workloads)
    unknown = set(names) - set(all_workloads)
    if unknown:
        raise SystemExit(f"unknown workloads: {sorted(unknown)}")
    workloads = [all_workloads[n] for n in names
                 if not args.experiments or all_workloads[n].experiment in args.experiments]
    runs = plan(args.cardinalities, args.repetitions, [w.name for w in workloads], args.models)

    todo, existing = [], []
    for r in runs:
        card, rep, w, m = r
        done = all(f.exists() for f in run_paths(args.out, card, w, m, rep))
        (existing if done else todo).append(r)
    if existing and not args.resume:
        raise SystemExit(f"{len(existing)} runs already have outputs in {args.out}: "
                         "use --resume to skip them, or another --out")
    print(f"{len(runs)} runs planned, {len(existing)} already done, {len(todo)} to execute")
    if args.dry_run:
        for card, rep, w, m in todo:
            print(f"card{card} rep{rep} {w:<28} {m}")
        return

    client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017"), w=WRITE_CONCERN)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "environment.json").write_text(json.dumps(environment(client), indent=2))

    t_start, index, index_card = time.perf_counter(), None, None
    for i, (card, rep, w, m) in enumerate(todo, 1):
        if card != index_card:
            folder = args.data / f"card{card}"
            for name in args.models:
                if ensure_reference(client, name, card, folder, args.prefix):
                    print(f"reference {name} card{card} loaded", flush=True)
            index, index_card = DatasetIndex.from_folder(folder), card
        t_restore = restore(client, m, card, args.prefix)
        model = MODELS[m](client[f"{args.prefix}_{m}_card{card}"])
        s = run(model, all_workloads[w], card, rep, index, args.out)
        elapsed = time.perf_counter() - t_start
        eta = elapsed / i * (len(todo) - i)
        print(f"[{i}/{len(todo)}] card{card} rep{rep} {w:<28} {m:<12} "
              f"{s['throughput_ops_s']:8.0f} ops/s  restore {t_restore:4.1f} s  "
              f"ETA {eta / 60:5.1f} min", flush=True)
    print(f"done in {(time.perf_counter() - t_start) / 60:.1f} min -> {collect(args.out)}")


if __name__ == "__main__":
    main()
