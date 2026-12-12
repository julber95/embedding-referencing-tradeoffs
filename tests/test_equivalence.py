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
from models import EmbeddingModel, FakeModel, HybridModel, ReferencingModel  # noqa: E402
from models.base import RECENT_ORDERS  # noqa: E402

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
    hyb = HybridModel(mc["test_nosql_hybrid"])
    emb.load(customers, orders)
    ref.load(customers, orders)
    hyb.load(customers, orders)
    yield emb, ref, hyb, customers, orders, real
    if real:
        for name in ("embedding", "referencing", "hybrid"):
            mc.drop_database(f"test_nosql_{name}")


def all_equal(values):
    return all(v == values[0] for v in values[1:])


def compare_reads(models, customers, orders, rng):
    for cid in rng.sample([c["_id"] for c in customers], N_SAMPLES):
        assert all_equal([m.get_customer(cid) for m in models])
        assert all_equal([m.get_customer_orders(cid) for m in models])
        assert all_equal([m.get_customer_with_orders(cid) for m in models])
        recent = [m.get_recent_orders(cid) for m in models]
        assert all_equal(recent)
        assert recent[0] == models[0].get_customer_orders(cid)[-RECENT_ORDERS:]
    for oid in rng.sample([o["_id"] for o in orders], N_SAMPLES):
        found = [m.get_order(oid) for m in models]
        assert found[0] is not None and all_equal(found)


def test_same_document_count(models):
    emb, ref, hyb, customers, orders, _ = models
    assert emb.customers.count_documents({}) == len(customers)
    assert ref.customers.count_documents({}) == len(customers)
    assert ref.orders.count_documents({}) == len(orders)
    n_embedded = sum(len(d["orders"]) for d in emb.customers.find({}, {"orders._id": 1}))
    assert n_embedded == len(orders)
    assert hyb.customers.count_documents({}) == len(customers)
    assert hyb.orders.count_documents({}) == len(orders)


def test_identical_reads(models):
    emb, ref, hyb, customers, orders, _ = models
    compare_reads((emb, ref, hyb), customers, orders, random.Random(1))


def test_identical_writes(models):
    emb, ref, hyb, customers, orders, _ = models
    trio = (emb, ref, hyb)
    rng = random.Random(2)
    customer_ids = [c["_id"] for c in customers]
    order_ids = [o["_id"] for o in orders]
    next_id = max(order_ids) + 1
    for _ in range(N_SAMPLES):
        oid, status = rng.choice(order_ids), rng.choice(["paid", "delivered", "cancelled"])
        assert all_equal([m.update_order(oid, status) for m in trio])
        cid, city = rng.choice(customer_ids), f"City-{rng.randint(1, 10**6)}"
        assert [m.update_customer(cid, city) for m in trio] == [1, 1, 1]
        new_order = {"_id": next_id, "date": "2026-12-07T10:00:00", "status": "pending",
                     "amount": 10.0, "items": []}
        for m in trio:
            m.add_order(cid, dict(new_order))
        assert all_equal([m.get_order(next_id) for m in trio])
        assert hyb.get_recent_orders(cid)[-1]["_id"] == next_id
        next_id += 1
    # After the writes, both models must still return the same thing.
    compare_reads(trio, customers, orders, random.Random(3))


def test_query_count(models):
    emb, ref, _, customers, _, _ = models
    cid = customers[0]["_id"]
    emb.reset_counter(); ref.reset_counter()
    emb.get_customer_with_orders(cid)
    ref.get_customer_with_orders(cid)
    assert (emb.n_queries, ref.n_queries) == (1, 2)


def test_recent_orders_query_count(models):
    emb, ref, hyb, customers, _, _ = models
    cid = customers[0]["_id"]
    for m in (emb, ref, hyb):
        m.reset_counter()
        assert m.get_recent_orders(cid)
        assert m.n_queries == 1


def test_recent_orders_unknown_customer(models):
    for m in models[:3]:
        assert m.get_recent_orders(-1) == []


def test_storage_stats(models):
    emb, ref, hyb, _, _, real = models
    if not real:
        pytest.skip("collStats does not exist in mongomock: run with MONGO_URI")
    for m in (emb, ref, hyb):
        s = m.storage_stats()["total"]
        assert s["size"] > 0 and s["count"] > 0


def test_fake_model():
    f = FakeModel()
    f.get_customer(1); f.update_order(1, "paid")
    assert f.n_queries == 2


def test_fake_model_supports_every_operation():
    """The runner is developed against FakeModel: it must expose all 8 operations."""
    m = FakeModel()
    m.get_customer(1); m.get_customer_orders(1); m.get_order(1)
    m.get_customer_with_orders(1); m.get_recent_orders(1)
    m.update_order(1, "paid"); m.update_customer(1, "Lyon"); m.add_order(1, {})
    assert m.n_queries == 8


def test_hybrid_recent_orders_respects_contract(models):
    """A larger subset still returns RECENT_ORDERS orders; a smaller one is refused."""
    _, _, hyb, customers, orders, _ = models
    client = hyb.db.client
    try:   # fresh copies: the shared fixture databases were modified by earlier tests
        bigger = HybridModel(client["test_nosql_hybrid_k8"], subset_size=RECENT_ORDERS + 3)
        fresh_ref = ReferencingModel(client["test_nosql_referencing_k8"])
        for m in (bigger, fresh_ref):
            m.load(customers, orders)
        for cid in [c["_id"] for c in customers[:50]]:
            assert bigger.get_recent_orders(cid) == fresh_ref.get_recent_orders(cid)
        with pytest.raises(ValueError, match="subset_size"):
            HybridModel(hyb.db, subset_size=RECENT_ORDERS - 1).get_recent_orders(customers[0]["_id"])
    finally:
        client.drop_database("test_nosql_hybrid_k8")
        client.drop_database("test_nosql_referencing_k8")
