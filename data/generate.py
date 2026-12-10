"""Customer / order data generator for the embedding vs referencing project.

Usage:
    uv run python data/generate.py --n-customers 100000 --cardinality 5   --seed 42
    uv run python data/generate.py --n-customers 10000  --cardinality 50  --seed 42
    uv run python data/generate.py --n-customers 1000   --cardinality 500 --seed 42

With these settings, each dataset holds about 500,000 orders (~380 MB of JSONL):
only the distribution of orders across customers changes from one dataset to another.

Output (JSON Lines, one line = one document):
    data/out/card<C>/customers.jsonl
    data/out/card<C>/orders.jsonl
    data/out/card<C>/meta.json      (parameters + statistics)

The data is identical for a given seed: both models load exactly the same files.
"""
import argparse
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

from faker import Faker

STATUSES = ["pending", "paid", "shipped", "delivered", "cancelled"]
N_PRODUCTS = 200
START_DATE = datetime(2022, 1, 1)
END_DATE = datetime(2026, 11, 30)


def generate_products(rng: random.Random, fake: Faker):
    products = []
    for i in range(1, N_PRODUCTS + 1):
        products.append({
            "product_id": i,
            "name": fake.unique.catch_phrase()[:40],
            "price": round(rng.uniform(2, 300), 2),
        })
    return products


def random_date(rng: random.Random, start: datetime, end: datetime) -> datetime:
    seconds = int((end - start).total_seconds())
    return start + timedelta(seconds=rng.randint(0, seconds))


def generate(n_customers: int, cardinality: int, seed: int = 42):
    """Return (customers, orders). The number of orders per customer is uniformly
    distributed over [1, 2*cardinality - 1]: mean = cardinality."""
    rng = random.Random(seed)
    fake = Faker("fr_FR")
    fake.seed_instance(seed)
    products = generate_products(rng, fake)

    customers, orders = [], []
    order_id = 1
    for customer_id in range(1, n_customers + 1):
        signup = random_date(rng, START_DATE, END_DATE - timedelta(days=30))
        customers.append({
            "_id": customer_id,
            "name": fake.name(),
            "email": fake.email(),
            "city": fake.city(),
            "signup_date": signup.isoformat(),
        })
        n = rng.randint(1, 2 * cardinality - 1)
        dates = sorted(random_date(rng, signup, END_DATE) for _ in range(n))
        for d in dates:
            items = []
            for p in rng.sample(products, rng.randint(2, 10)):
                items.append({
                    "product_id": p["product_id"],
                    "name": p["name"],
                    "quantity": rng.randint(1, 5),
                    "unit_price": p["price"],
                })
            orders.append({
                "_id": order_id,
                "customer_id": customer_id,
                "date": d.isoformat(),
                "status": rng.choice(STATUSES),
                "amount": round(sum(i["quantity"] * i["unit_price"] for i in items), 2),
                "items": items,
            })
            order_id += 1
    return customers, orders


def write_jsonl(path: Path, docs):
    with path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-customers", type=int, default=100_000)
    p.add_argument("--cardinality", type=int, default=5,
                   help="mean number of orders per customer (5, 50 or 500 in the protocol)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    args = p.parse_args()

    customers, orders = generate(args.n_customers, args.cardinality, args.seed)
    folder = args.out / f"card{args.cardinality}"
    folder.mkdir(parents=True, exist_ok=True)
    write_jsonl(folder / "customers.jsonl", customers)
    write_jsonl(folder / "orders.jsonl", orders)

    size = sum(f.stat().st_size for f in folder.glob("*.jsonl"))
    per_customer = {}
    for o in orders:
        per_customer[o["customer_id"]] = per_customer.get(o["customer_id"], 0) + 1
    meta = {
        "n_customers": args.n_customers,
        "target_cardinality": args.cardinality,
        "seed": args.seed,
        "n_orders": len(orders),
        "orders_per_customer_mean": round(len(orders) / len(customers), 2),
        "orders_per_customer_max": max(per_customer.values()),
        "jsonl_size_mb": round(size / 1e6, 1),
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    if size > 1.5e9:
        print("Warning: more than 1.5 GB of data, reduce --n-customers to fit in memory.")


if __name__ == "__main__":
    main()
