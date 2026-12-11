"""The sequence of a run must be deterministic, follow the workload exactly,
and contain only effective writes (every update changes a value)."""
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import mongomock
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from generate import STATUSES, generate  # noqa: E402

from bench.sequence import DatasetIndex, Op, build_sequence, quotas  # noqa: E402
from bench.workloads import READS, load_workloads  # noqa: E402
from models import EmbeddingModel, HybridModel, ReferencingModel  # noqa: E402


@pytest.fixture(scope="module")
def data():
    customers, orders = generate(300, 5, seed=42)
    return customers, orders, DatasetIndex.from_records(customers, orders)


@pytest.fixture(scope="module")
def workloads():
    return load_workloads()


def test_quotas_are_exact():
    assert sum(quotas({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}, 10).values()) == 10
    assert quotas({"get_customer": 0.4, "get_order": 0.6}, 10000) == {"get_customer": 4000, "get_order": 6000}


def test_same_seed_same_sequence(data, workloads):
    _, _, index = data
    w = workloads["mixed"]
    assert build_sequence(w, 42, index) == build_sequence(w, 42, index)
    assert build_sequence(w, 42, index).measured != build_sequence(w, 43, index).measured


def test_counts_match_workload(data, workloads):
    _, _, index = data
    for w in workloads.values():
        seq = build_sequence(w, 42, index)
        assert len(seq.measured) == w.n_operations
        counts = Counter(op.name for op in seq.measured)
        assert counts == +Counter(quotas(w.operations, w.n_operations))


def test_warmup_is_read_only(data, workloads):
    _, _, index = data
    seq = build_sequence(workloads["transactional"], 42, index)
    assert len(seq.warmup) == workloads["transactional"].warmup
    assert all(op.name in READS for op in seq.warmup)


def test_arguments(data, workloads):
    customers, orders, index = data
    seq = build_sequence(workloads["transactional"], 42, index)
    status = {o["_id"]: o["status"] for o in orders}
    city = {c["_id"]: c["city"] for c in customers}
    new_ids = []
    for op in seq.measured:
        if op.name == "update_order":
            oid, s = op.args
            assert s in STATUSES and s != status[oid]
            status[oid] = s
        elif op.name == "update_customer":
            cid, c = op.args
            assert c != city[cid]
            city[cid] = c
        elif op.name == "add_order":
            cid, order = op.args
            assert cid in city
            assert 2 <= len(order["items"]) <= 10 and order["status"] == "pending"
            assert order["amount"] == round(sum(i["quantity"] * i["unit_price"] for i in order["items"]), 2)
            new_ids.append(order["_id"])
        elif op.name == "get_order":
            assert op.args[0] in status
        else:
            assert op.args[0] in city
    assert new_ids == list(range(index.max_order_id + 1, index.max_order_id + 1 + len(new_ids)))


def test_every_write_is_effective_on_all_models(data, workloads):
    """Replayed on each model, every write must report exactly one change."""
    customers, orders, index = data
    w = replace(workloads["transactional"], n_operations=2000)   # keeps the test fast
    seq = build_sequence(w, 42, index)
    mc = mongomock.MongoClient()
    for cls in (EmbeddingModel, ReferencingModel, HybridModel):
        m = cls(mc[f"seq_{cls.name}"])
        m.load(customers, orders)
        for op in seq.measured:
            result = getattr(m, op.name)(*op.args)
            if op.name not in READS:
                assert result == 1, (cls.name, op)


def test_write_only_workload_needs_zero_warmup(data, workloads):
    """E.g. calibrating update_order alone (P3): allowed with warmup = 0, refused otherwise."""
    _, _, index = data
    ops = {op: 0.0 for op in workloads["crm"].operations} | {"update_order": 1.0}
    w = replace(workloads["crm"], name="only_w1", operations=ops, n_operations=100)
    assert build_sequence(replace(w, warmup=0), 42, index).warmup == []
    with pytest.raises(ValueError, match="no reads"):
        build_sequence(w, 42, index)
