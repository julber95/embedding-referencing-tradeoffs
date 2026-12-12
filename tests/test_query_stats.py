"""bench.query_stats: profiler entries per application operation.
The profiler needs a real MongoDB (run with MONGO_URI); the checks on entries do not."""
import csv
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from generate import generate, write_jsonl  # noqa: E402

from bench import query_stats  # noqa: E402
from bench.query_stats import (COLUMNS, ProfileMismatch, check_entries, measure,  # noqa: E402
                               single_operation, summarize)
from bench.restore import ensure_reference  # noqa: E402
from bench.sequence import DatasetIndex, build_sequence  # noqa: E402
from bench.workloads import OPERATIONS  # noqa: E402

PREFIX = "test_query_stats"
N = 20
needs_mongo = pytest.mark.skipif(not os.environ.get("MONGO_URI"), reason="needs a real MongoDB: set MONGO_URI")


def dataset(folder: Path, n_customers: int, cardinality: int):
    customers, orders = generate(n_customers, cardinality, seed=42)
    folder.mkdir(parents=True)
    write_jsonl(folder / "customers.jsonl", customers)
    write_jsonl(folder / "orders.jsonl", orders)
    (folder / "meta.json").write_text(json.dumps({"n_orders": len(orders), "seed": 42}))
    return DatasetIndex.from_records(customers, orders)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from pymongo import MongoClient
    data = tmp_path_factory.mktemp("data")
    indexes = {5: dataset(data / "card5", 200, 5), 150: dataset(data / "card150", 30, 150)}
    client = MongoClient(os.environ["MONGO_URI"], w=1)
    yield client, data, indexes
    for name in client.list_database_names():
        if name.startswith(PREFIX):
            client.drop_database(name)


def stats(setup, model, operation, cardinality=5):
    client, data, indexes = setup
    ensure_reference(client, model, cardinality, data / f"card{cardinality}", PREFIX)
    return measure(client, model, cardinality, operation, N, indexes[cardinality], PREFIX)


# --- without MongoDB -------------------------------------------------------------
def entry(op="query", ns="db.customers", **fields):
    base = {"keysExamined": 1, "docsExamined": 1, "nreturned": 1, "responseLength": 100}
    return {"op": op, "ns": ns, **base, **fields}


def test_entry_count_must_match_n_queries():
    entries = [entry(), entry(ns="db.orders")]
    check_entries(entries, 2, "db", ("customers", "orders"))
    with pytest.raises(ProfileMismatch, match="2 commands in system.profile, but the model counted 3"):
        check_entries(entries, 3, "db", ("customers", "orders"))
    with pytest.raises(ProfileMismatch, match="counted 1"):
        check_entries(entries, 1, "db", ("customers", "orders"))


def test_getmore_is_not_a_command():
    entries = [entry(ns="db.orders"), entry(op="getmore", ns="db.orders")]
    check_entries(entries, 1, "db", ("orders",))
    s = summarize(entries, 1)
    assert s["commands_per_op"] == 1 and s["getmores_per_op"] == 1 and s["docs_examined_per_op"] == 2


def test_unexpected_entries_are_refused():
    with pytest.raises(ProfileMismatch, match="db.other"):
        check_entries([entry(ns="db.other")], 1, "db", ("customers",))
    with pytest.raises(ProfileMismatch, match="'remove'"):
        check_entries([entry(op="remove")], 1, "db", ("customers",))
    with pytest.raises(ProfileMismatch, match="findAndModify"):
        check_entries([entry(op="command", command={"aggregate": "customers"})], 1, "db", ("customers",))
    incomplete = entry()
    del incomplete["docsExamined"]
    with pytest.raises(ProfileMismatch, match="docsExamined"):
        check_entries([incomplete], 1, "db", ("customers",))


def test_response_size_unknown_when_an_update_is_involved():
    s = summarize([entry(op="update", ns="db.customers")], 1)
    assert s["response_bytes_per_op"] != s["response_bytes_per_op"]   # NaN
    assert s["nreturned_per_op"] == 0 and s["docs_examined_per_op"] == 1


def test_single_operation_workload():
    customers, orders = generate(50, 5, seed=1)
    index = DatasetIndex.from_records(customers, orders)
    for op in OPERATIONS:
        seq = build_sequence(single_operation(op, 30), 42, index)
        assert seq.warmup == [] and len(seq.measured) == 30
        assert {o.name for o in seq.measured} == {op}


# --- with MongoDB ------------------------------------------------------------------
@needs_mongo
@pytest.mark.parametrize("model, commands", [("embedding", 1), ("referencing", 2)])
def test_customer_with_orders_commands(setup, model, commands):
    s = stats(setup, model, "get_customer_with_orders")
    assert s["commands_per_op"] == commands and s["getmores_per_op"] == 0
    assert s["docs_examined_per_op"] > 0 and s["keys_examined_per_op"] > 0
    assert s["nreturned_per_op"] == (1 if model == "embedding" else s["docs_examined_per_op"])
    assert s["response_bytes_per_op"] > 0


@needs_mongo
def test_writes(setup):
    e = stats(setup, "embedding", "update_order")
    assert e["commands_per_op"] == 1 and e["keys_examined_per_op"] == 1
    assert e["plan_summaries"] == "IXSCAN { orders._id: 1 }"
    r = stats(setup, "referencing", "add_order")
    assert r["commands_per_op"] == 1 and r["docs_examined_per_op"] == 0 and r["response_bytes_per_op"] > 0
    h = stats(setup, "hybrid", "add_order")
    assert h["commands_per_op"] == 3


@needs_mongo
def test_getmore_beyond_first_batch(setup):
    """More than 101 orders per customer: the cursor needs getMore, not counted in n_queries."""
    s = stats(setup, "referencing", "get_customer_orders", cardinality=150)
    assert s["commands_per_op"] == 1 and s["getmores_per_op"] > 0
    assert s["nreturned_per_op"] > 101


@needs_mongo
def test_cli_writes_one_row_per_operation(setup, tmp_path, monkeypatch):
    _, data, _ = setup
    out = tmp_path / "qs.csv"
    monkeypatch.setattr(sys, "argv", ["query_stats", "--cardinalities", "5", "--models", "embedding",
                                      "referencing", "--n", "10", "--data", str(data),
                                      "--prefix", PREFIX, "--out", str(out)])
    query_stats.main()
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == COLUMNS and len(rows) == 2 * len(OPERATIONS)
    assert {(r["model"], r["operation"]) for r in rows} == {(m, op) for m in ("embedding", "referencing")
                                                           for op in OPERATIONS}
    assert all(r["mongodb_version"].startswith("7.") and r["n_ops"] == "10" for r in rows)
