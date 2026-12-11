"""Storage and duplication report: one row per (model, cardinality).

Loads each dataset into each model (unless already loaded with the right number of
documents), then reads collStats and measures document sizes with $bsonSize.

Duplication = bytes stored twice / total data size. Only the hybrid model duplicates
data (its recent_orders copies); embedding and referencing store each order once.

Usage:
    uv run python scripts/storage_report.py                  # 3 models x cardinalities 5, 50, 500
    uv run python scripts/storage_report.py --reload         # force reloading every database
    uv run python scripts/storage_report.py --cardinalities 50 --models embedding hybrid

Output: results/storage.csv, results/storage.md, results/storage.tex
"""
import argparse
import csv
import os
import sys
from pathlib import Path

from pymongo import MongoClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from load import db_name, read_jsonl  # noqa: E402
from models import MODELS  # noqa: E402

COLUMNS = ["model", "cardinality", "n_customers", "n_orders", "n_documents",
           "data_mb", "storage_mb", "index_mb", "customer_doc_avg_kb", "customer_doc_max_kb",
           "duplicated_mb", "duplication_pct"]


def is_loaded(model, n_customers, n_orders):
    """True if the database already holds exactly this dataset."""
    if model.customers.estimated_document_count() != n_customers:
        return False
    if "orders" in model.collections and model.orders.estimated_document_count() != n_orders:
        return False
    return True


def customer_doc_sizes(model):
    """Average and maximum BSON size of a customer document, in bytes."""
    res = list(model.customers.aggregate([
        {"$project": {"s": {"$bsonSize": "$$ROOT"}}},
        {"$group": {"_id": None, "avg": {"$avg": "$s"}, "max": {"$max": "$s"}}},
    ]))
    return (res[0]["avg"], res[0]["max"]) if res else (0, 0)


def duplicated_bytes(model):
    """Bytes of order copies embedded in the customers (hybrid subset only)."""
    if model.name != "hybrid":
        return 0
    res = list(model.customers.aggregate([
        {"$project": {"s": {"$sum": {"$map": {"input": "$recent_orders",
                                              "in": {"$bsonSize": "$$this"}}}}}},
        {"$group": {"_id": None, "total": {"$sum": "$s"}}},
    ]))
    return res[0]["total"] if res else 0


def to_markdown(rows):
    head = ["Model", "Card.", "Docs", "Data (MB)", "Storage (MB)", "Indexes (MB)",
            "Customer doc avg / max (KB)", "Duplication"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append(f"| {r['model']} | {r['cardinality']} | {r['n_documents']:,} | {r['data_mb']} | "
                     f"{r['storage_mb']} | {r['index_mb']} | {r['customer_doc_avg_kb']} / "
                     f"{r['customer_doc_max_kb']} | {r['duplication_pct']} % |")
    return "\n".join(lines) + "\n"


def to_latex(rows):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Storage and duplication per model and cardinality.}",
        r"\label{tab:storage}",
        r"\small",
        r"\begin{tabular}{llrrrrr}",
        r"\hline",
        r"Model & $C$ & Data & Storage & Indexes & Max doc & Dup. \\",
        r" & & (MB) & (MB) & (MB) & (KB) & (\%) \\",
        r"\hline",
    ]
    for r in rows:
        lines.append(f"{r['model']} & {r['cardinality']} & {r['data_mb']} & {r['storage_mb']} & "
                     f"{r['index_mb']} & {r['customer_doc_max_kb']} & {r['duplication_pct']} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cardinalities", nargs="+", type=int, default=[5, 50, 500])
    p.add_argument("--models", nargs="+", default=["embedding", "referencing", "hybrid"])
    p.add_argument("--data", type=Path, default=ROOT / "data" / "out")
    p.add_argument("--prefix", default="nosql")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--reload", action="store_true", help="reload databases even if already loaded")
    args = p.parse_args()

    client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017"))
    rows = []
    for card in args.cardinalities:
        folder = args.data / f"card{card}"
        customers = read_jsonl(folder / "customers.jsonl")
        orders = read_jsonl(folder / "orders.jsonl")
        for name in args.models:
            model = MODELS[name](client[db_name(args.prefix, name, card)])
            if args.reload or not is_loaded(model, len(customers), len(orders)):
                print(f"loading {name} card{card} ...", flush=True)
                model.load(customers, orders)
            total = model.storage_stats()["total"]
            avg, mx = customer_doc_sizes(model)
            dup = duplicated_bytes(model)
            rows.append({
                "model": name,
                "cardinality": card,
                "n_customers": len(customers),
                "n_orders": len(orders),
                "n_documents": total["count"],
                "data_mb": round(total["size"] / 1e6, 1),
                "storage_mb": round(total["storageSize"] / 1e6, 1),
                "index_mb": round(total["totalIndexSize"] / 1e6, 1),
                "customer_doc_avg_kb": round(avg / 1e3, 1),
                "customer_doc_max_kb": round(mx / 1e3, 1),
                "duplicated_mb": round(dup / 1e6, 1),
                "duplication_pct": round(100 * dup / total["size"], 1) if total["size"] else 0.0,
            })
            print(rows[-1], flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "storage.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (args.out / "storage.md").write_text(to_markdown(rows))
    (args.out / "storage.tex").write_text(to_latex(rows))
    print("\n" + to_markdown(rows))


if __name__ == "__main__":
    main()
