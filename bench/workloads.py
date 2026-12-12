"""Contract 2: read workloads.yaml and expand it into concrete workloads.

A workload = a name, the experiment it belongs to ("S" for the 5 scenarios,
"A" / "B" / "C" for the trajectories), the frequency of each of the 8 operations,
and the run parameters (n_operations, warmup, seeds).

    uv run python -m bench.workloads            # print every expanded workload
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "workloads.yaml"

READS = ("get_customer", "get_customer_orders", "get_order", "get_customer_with_orders",
         "get_recent_orders")
WRITES = ("update_order", "update_customer", "add_order")
OPERATIONS = READS + WRITES
SHORT = {op: f"R{i}" for i, op in enumerate(READS, 1)} | {op: f"W{i}" for i, op in enumerate(WRITES, 1)}
TOLERANCE = 1e-9


@dataclass(frozen=True)
class Workload:
    name: str
    experiment: str            # "S", "A", "B" or "C"
    operations: dict           # operation -> frequency (fraction, sums to 1)
    n_operations: int
    warmup: int
    seeds: tuple

    @property
    def write_pct(self) -> float:
        return round(100 * sum(self.operations[op] for op in WRITES), 6)


def check_operations(name: str, ops: dict) -> dict:
    """All 8 operations must be given explicitly, with frequencies summing to 1."""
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


def shift(base: dict, from_op: str, to_op: str, t: float) -> dict:
    """Move the fraction t of from_op's frequency to to_op, everything else unchanged."""
    ops = dict(base)
    ops[from_op] = (1 - t) * base[from_op]
    ops[to_op] = base[to_op] + t * base[from_op]
    return ops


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
    if kind == "shift":
        base_name, a, b, n = spec["base"], spec["from_op"], spec["to_op"], spec["steps"]
        if base_name not in scenarios:
            raise ValueError(f"trajectory {label}: unknown base scenario {base_name!r}")
        for op in (a, b):
            if op not in OPERATIONS:
                raise ValueError(f"trajectory {label}: unknown operation {op!r}")
        if a == b:
            raise ValueError(f"trajectory {label}: from_op and to_op are both {a!r}")
        if not isinstance(n, int) or n < 2:
            raise ValueError(f"trajectory {label}: at least 2 steps are needed, got {n!r}")
        if scenarios[base_name][a] == 0:
            raise ValueError(f"trajectory {label}: {a!r} has frequency 0 in {base_name!r}, nothing to shift")
        return [(f"{base_name}_{SHORT[a].lower()}_to_{SHORT[b].lower()}_{k:02d}",
                 shift(scenarios[base_name], a, b, k / (n - 1))) for k in range(n)]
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
    print(f"{'experiment':<11}{'workload':<28}" + "".join(f"{SHORT[op]:>7}" for op in OPERATIONS)
          + f"{'write %':>9}")
    for w in workloads.values():
        print(f"{w.experiment:<11}{w.name:<28}"
              + "".join(f"{100 * w.operations[op]:7.2f}" for op in OPERATIONS) + f"{w.write_pct:9.2f}")


if __name__ == "__main__":
    main()
