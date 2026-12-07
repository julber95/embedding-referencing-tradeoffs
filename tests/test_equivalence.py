"""The assignment requires the models to represent the same information and support
the same operations. These tests check it on 100 randomly drawn ids, before AND after
a series of identical writes.

    uv run pytest tests/                                         # simulated database (mongomock)
    MONGO_URI=mongodb://localhost:27017 uv run pytest tests/     # real MongoDB (Docker)
"""
import os
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from generate import generate  # noqa: E402
from models import EmbeddingModel, FakeModel, ReferencingModel  # noqa: E402

N_CUSTOMERS, CARDINALITY, N_SAMPLES = 300, 5, 100


def open_client():
    uri = os.environ.get("MONGO_URI")
    if uri:
        from pymongo import MongoClient
        return MongoClient(uri), True
    import mongomock
    return mongomock.MongoClient(), False


@pytest.fixture(scope="module")
def models():
    customers, orders = generate(N_CUSTOMERS, CARDINALITY, seed=42)
    mc, real = open_client()
    emb = EmbeddingModel(mc["test_nosql_embedding"])
    ref = ReferencingModel(mc["test_nosql_referencing"])
    emb.load(customers, orders)
    ref.load(customers, orders)
    yield emb, ref, customers, orders, real
    if real:
        mc.drop_database("test_nosql_embedding")
        mc.drop_database("test_nosql_referencing")


def compare_reads(emb, ref, customers, orders, rng):
    for cid in rng.sample([c["_id"] for c in customers], N_SAMPLES):
        assert emb.get_customer(cid) == ref.get_customer(cid)
        assert emb.get_customer_orders(cid) == ref.get_customer_orders(cid)
        assert emb.get_customer_with_orders(cid) == ref.get_customer_with_orders(cid)
    for oid in rng.sample([o["_id"] for o in orders], N_SAMPLES):
        a, b = emb.get_order(oid), ref.get_order(oid)
        assert a is not None and a == b


def test_same_document_count(models):
    emb, ref, customers, orders, _ = models
    assert emb.customers.count_documents({}) == len(customers)
    assert ref.customers.count_documents({}) == len(customers)
    assert ref.orders.count_documents({}) == len(orders)
    n_embedded = sum(len(d["orders"]) for d in emb.customers.find({}, {"orders._id": 1}))
    assert n_embedded == len(orders)


def test_identical_reads(models):
    emb, ref, customers, orders, _ = models
    compare_reads(emb, ref, customers, orders, random.Random(1))


def test_identical_writes(models):
    emb, ref, customers, orders, _ = models
    rng = random.Random(2)
    customer_ids = [c["_id"] for c in customers]
    order_ids = [o["_id"] for o in orders]
    next_id = max(order_ids) + 1
    for _ in range(N_SAMPLES):
        oid, status = rng.choice(order_ids), rng.choice(["paid", "delivered", "cancelled"])
        assert emb.update_order(oid, status) == ref.update_order(oid, status)
        cid, city = rng.choice(customer_ids), f"City-{rng.randint(1, 10**6)}"
        assert emb.update_customer(cid, city) == ref.update_customer(cid, city) == 1
        new_order = {"_id": next_id, "date": "2026-12-07T10:00:00", "status": "pending",
                     "amount": 10.0, "items": []}
        emb.add_order(cid, dict(new_order))
        ref.add_order(cid, dict(new_order))
        assert emb.get_order(next_id) == ref.get_order(next_id)
        next_id += 1
    # After the writes, both models must still return the same thing.
    compare_reads(emb, ref, customers, orders, random.Random(3))


def test_query_count(models):
    emb, ref, customers, _, _ = models
    cid = customers[0]["_id"]
    emb.reset_counter(); ref.reset_counter()
    emb.get_customer_with_orders(cid)
    ref.get_customer_with_orders(cid)
    assert (emb.n_queries, ref.n_queries) == (1, 2)


def test_storage_stats(models):
    emb, ref, _, _, real = models
    if not real:
        pytest.skip("collStats does not exist in mongomock: run with MONGO_URI")
    for m in (emb, ref):
        s = m.storage_stats()["total"]
        assert s["size"] > 0 and s["count"] > 0


def test_fake_model():
    f = FakeModel()
    f.get_customer(1); f.update_order(1, "paid")
    assert f.n_queries == 2
