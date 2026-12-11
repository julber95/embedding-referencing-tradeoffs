"""Contract 2: read workloads.yaml and expand it into concrete workloads.

A workload = a name, the experiment it belongs to ("S" for the 5 scenarios,
"A" / "B" for the trajectories), the frequency of each of the 7 operations,
and the run parameters (n_operations, warmup, seeds).

    uv run python -m bench.workloads            # print every expanded workload
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "workloads.yaml"

READS = ("get_customer", "get_customer_orders", "get_order", "get_customer_with_orders")
WRITES = ("update_order", "update_customer", "add_order")
OPERATIONS = READS + WRITES
TOLERANCE = 1e-9


@dataclass(frozen=True)
class Workload:
    name: str
    experiment: str            # "S", "A" or "B"
    operations: dict           # operation -> frequency (fraction, sums to 1)
    n_operations: int
    warmup: int
    seeds: tuple

    @property
    def write_pct(self) -> float:
        return round(100 * sum(self.operations[op] for op in WRITES), 6)


def check_operations(name: str, ops: dict) -> dict:
    """All 7 operations must be given explicitly, with frequencies summing to 1."""
    missing = set(OPERATIONS) - set(ops)
    unknown = set(ops) - set(OPERATIONS)
    if missing or unknown:
        raise ValueError(f"workload {name!r}: missing {sorted(missing)}, unknown {sorted(unknown)}")
    if any(not isinstance(p, (int, float)) or p < 0 for p in ops.values()):
        raise ValueError(f"workload {name!r}: frequencies must be non-negative numbers")
    total = sum(ops.values())
    if abs(total - 1) > TOLERANCE:
        raise ValueError(f"workload {name!r}: frequencies sum to {total}, not 1")
    return {op: float(ops[op]) for op in OPERATIONS}


def write_share(base: dict, write_pct: float) -> dict:
    """Same relative mix inside reads and inside writes, with `write_pct` % of writes."""
    w = write_pct / 100
    base_w = sum(base[op] for op in WRITES)
    if not 0 < base_w < 1:
        raise ValueError("the base workload must contain both reads and writes")
    ops = {op: (1 - w) * base[op] / (1 - base_w) for op in READS}
    ops.update({op: w * base[op] / base_w for op in WRITES})
    return ops


def interpolate(start: dict, end: dict, t: float) -> dict:
    return {op: (1 - t) * start[op] + t * end[op] for op in OPERATIONS}


def expand_trajectory(label: str, spec: dict, scenarios: dict) -> list[tuple[str, dict]]:
    kind = spec["kind"]
    if kind == "write_share":
        base_name = spec["base"]
        r = spec["write_pct"]
        levels = range(r["start"], r["stop"] + 1, r["step"])
        if levels[-1] != r["stop"]:
            raise ValueError(f"trajectory {label}: step {r['step']} does not reach {r['stop']}")
        return [(f"{base_name}_w{pct}", write_share(scenarios[base_name], pct)) for pct in levels]
    if kind == "interpolate":
        a, b, n = spec["from"], spec["to"], spec["steps"]
        if n < 2:
            raise ValueError(f"trajectory {label}: at least 2 steps are needed")
        return [(f"{a}_to_{b}_{k:02d}", interpolate(scenarios[a], scenarios[b], k / (n - 1)))
                for k in range(n)]
    raise ValueError(f"trajectory {label}: unknown kind {kind!r}")


def load_workloads(path: Path = DEFAULT_PATH) -> dict[str, Workload]:
    """Return every workload of the file (scenarios then trajectories), by name."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    d = cfg["defaults"]
    params = dict(n_operations=int(d["n_operations"]), warmup=int(d["warmup"]),
                  seeds=tuple(int(s) for s in d["seeds"]))

    scenarios = {name: check_operations(name, ops) for name, ops in cfg["scenarios"].items()}
    workloads = {name: Workload(name, "S", ops, **params) for name, ops in scenarios.items()}
    for label, spec in cfg["trajectories"].items():
        for name, ops in expand_trajectory(label, spec, scenarios):
            if name in workloads:
                raise ValueError(f"duplicate workload name {name!r}")
            workloads[name] = Workload(name, label, check_operations(name, ops), **params)
    return workloads


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", type=Path, default=DEFAULT_PATH)
    args = p.parse_args()
    workloads = load_workloads(args.file)
    short = ["R1", "R2", "R3", "R4", "W1", "W2", "W3"]
    print(f"{'experiment':<11}{'workload':<28}" + "".join(f"{s:>7}" for s in short) + f"{'write %':>9}")
    for w in workloads.values():
        print(f"{w.experiment:<11}{w.name:<28}"
              + "".join(f"{100 * w.operations[op]:7.2f}" for op in OPERATIONS) + f"{w.write_pct:9.2f}")


if __name__ == "__main__":
    main()
