"""Turn a workload into the exact sequence of operations of one run.

Everything is drawn in advance from the seed, so that every model replays
exactly the same operations with the same arguments:
- operation counts are exact quotas (largest remainder), then shuffled;
- customer and order ids are drawn uniformly among the INITIAL ids;
- update_order / update_customer always change the value (new status / city
  differs from the current one, tracked along the sequence);
- add_order inserts new orders built like data/generate.py, with increasing
  ids after the largest initial id, status "pending", dated after the data.
The warm-up only contains reads (same relative mix as the workload's reads),
drawn from a separate random stream, so it never modifies the database.
"""
import json
import math
import random
import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
from generate import END_DATE, STATUSES  # noqa: E402

from .workloads import READS, Workload  # noqa: E402

NEW_ORDER_STATUS = "pending"


@dataclass(frozen=True)
class Op:
    name: str      # method of contract 1
    args: tuple    # positional arguments of the method


@dataclass(frozen=True)
class Sequence:
    warmup: list
    measured: list


@dataclass
class DatasetIndex:
    """What the sequence needs to know about the initial data."""
    customer_ids: list
    cities: dict          # customer_id -> initial city
    order_ids: list
    statuses: dict        # order_id -> initial status
    products: list        # catalog: [{"product_id", "name", "price"}], sorted by id

    @property
    def max_order_id(self) -> int:
        return max(self.order_ids)

    @property
    def city_pool(self) -> list:
        return sorted(set(self.cities.values()))

    @classmethod
    def from_records(cls, customers, orders):
        cities = {c["_id"]: c["city"] for c in customers}
        statuses, catalog = {}, {}
        for o in orders:
            statuses[o["_id"]] = o["status"]
            for it in o["items"]:
                catalog[it["product_id"]] = {"product_id": it["product_id"],
                                             "name": it["name"], "price": it["unit_price"]}
        return cls(customer_ids=sorted(cities), cities=cities,
                   order_ids=sorted(statuses), statuses=statuses,
                   products=[catalog[k] for k in sorted(catalog)])

    @classmethod
    def from_folder(cls, folder: Path):
        """Read data/out/card<C>/ (the files loaded into MongoDB)."""
        def read(name):
            with (Path(folder) / name).open(encoding="utf-8") as f:
                for line in f:
                    yield json.loads(line)
        return cls.from_records(list(read("customers.jsonl")), read("orders.jsonl"))


def quotas(frequencies: dict, n: int) -> dict:
    """Exact number of each operation (largest remainder method, ties in key order)."""
    keys = list(frequencies)
    raw = {op: frequencies[op] * n for op in frequencies}
    counts = {op: math.floor(x) for op, x in raw.items()}
    order = sorted(frequencies, key=lambda op: (-(raw[op] - counts[op]), keys.index(op)))
    for op in order[: n - sum(counts.values())]:
        counts[op] += 1
    return counts


def shuffled_names(frequencies: dict, n: int, rng: random.Random) -> list:
    names = [op for op, k in quotas(frequencies, n).items() for _ in range(k)]
    rng.shuffle(names)
    return names


def new_order(rng: random.Random, products: list, order_id: int, k: int) -> dict:
    items = [{"product_id": p["product_id"], "name": p["name"],
              "quantity": rng.randint(1, 5), "unit_price": p["price"]}
             for p in rng.sample(products, rng.randint(2, 10))]
    return {
        "_id": order_id,
        "date": (END_DATE + timedelta(minutes=k)).isoformat(),
        "status": NEW_ORDER_STATUS,
        "amount": round(sum(i["quantity"] * i["unit_price"] for i in items), 2),
        "items": items,
    }


def draw_other(rng: random.Random, pool: list, current):
    """A value of the pool different from the current one."""
    choices = [v for v in pool if v != current]
    if not choices:
        raise ValueError(f"no value different from {current!r} in the pool")
    return rng.choice(choices)


def read_op(name: str, rng: random.Random, index: DatasetIndex) -> Op:
    if name == "get_order":
        return Op(name, (rng.choice(index.order_ids),))
    return Op(name, (rng.choice(index.customer_ids),))


def build_sequence(workload: Workload, seed: int, index: DatasetIndex) -> Sequence:
    # --- measured part --------------------------------------------------------
    rng = random.Random(seed)
    statuses, cities = dict(index.statuses), dict(index.cities)
    city_pool = index.city_pool
    next_id, k_new = index.max_order_id + 1, 0
    measured = []
    for name in shuffled_names(workload.operations, workload.n_operations, rng):
        if name in READS:
            measured.append(read_op(name, rng, index))
        elif name == "update_order":
            oid = rng.choice(index.order_ids)
            statuses[oid] = draw_other(rng, STATUSES, statuses[oid])
            measured.append(Op(name, (oid, statuses[oid])))
        elif name == "update_customer":
            cid = rng.choice(index.customer_ids)
            cities[cid] = draw_other(rng, city_pool, cities[cid])
            measured.append(Op(name, (cid, cities[cid])))
        elif name == "add_order":
            k_new += 1
            cid = rng.choice(index.customer_ids)
            measured.append(Op(name, (cid, new_order(rng, index.products, next_id, k_new))))
            next_id += 1
        else:
            raise ValueError(f"unknown operation {name!r}")

    # --- warm-up: reads only, separate random stream --------------------------
    if workload.warmup == 0:
        return Sequence(warmup=[], measured=measured)
    reads = {op: workload.operations[op] for op in READS}
    total = sum(reads.values())
    if total == 0:
        raise ValueError(f"workload {workload.name!r} has no reads: read-only warm-up impossible")
    wrng = random.Random(f"warmup-{seed}")
    warmup = [read_op(name, wrng, index)
              for name in shuffled_names({op: p / total for op, p in reads.items()},
                                         workload.warmup, wrng)]
    return Sequence(warmup=warmup, measured=measured)
