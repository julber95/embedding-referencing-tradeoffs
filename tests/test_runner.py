"""The runner must produce the contract 3 CSV and refuse a database in the wrong state."""
import sys
from dataclasses import replace
from pathlib import Path

import mongomock
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from generate import generate  # noqa: E402

from bench.runner import COLUMNS, RunError, run  # noqa: E402
from bench.sequence import DatasetIndex  # noqa: E402
from bench.workloads import load_workloads  # noqa: E402
from models import EmbeddingModel, FakeModel, ReferencingModel  # noqa: E402

N_OPS = 500


@pytest.fixture(scope="module")
def data():
    customers, orders = generate(200, 5, seed=42)
    return customers, orders, DatasetIndex.from_records(customers, orders)


@pytest.fixture(scope="module")
def crm():
    return replace(load_workloads()["crm"], n_operations=N_OPS, warmup=50)


def loaded(cls, data, name):
    customers, orders, _ = data
    m = cls(mongomock.MongoClient()[name])
    m.load(customers, orders)
    return m


def test_csv_follows_contract_3(data, crm, tmp_path):
    m = loaded(EmbeddingModel, data, "run_e")
    summary = run(m, crm, 5, 1, data[2], tmp_path)
    df = pd.read_csv(tmp_path / "card5" / "crm" / "embedding_rep1.csv.gz")
    assert list(df.columns) == COLUMNS and len(df) == N_OPS
    assert (df["experiment"] == "S").all() and (df["write_pct"] == 15).all()
    assert (df["latency_ms"] > 0).all()
    assert df["operation"].value_counts()["get_customer_with_orders"] == 200   # 40 % of 500
    assert summary["seed"] == 42 and summary["n_operations"] == N_OPS
    assert summary["throughput_ops_s"] > 0
    assert (tmp_path / "card5" / "crm" / "embedding_rep1.json").exists()


def test_n_queries_per_model(data, crm, tmp_path):
    for cls, r4_queries in ((EmbeddingModel, 1), (ReferencingModel, 2)):
        run(loaded(cls, data, f"nq_{cls.name}"), crm, 5, 1, data[2], tmp_path)
        df = pd.read_csv(tmp_path / "card5" / "crm" / f"{cls.name}_rep1.csv.gz")
        assert set(df.loc[df.operation == "get_customer_with_orders", "n_queries"]) == {r4_queries}


def test_same_operations_for_every_model(data, crm, tmp_path):
    for cls in (EmbeddingModel, ReferencingModel):
        run(loaded(cls, data, f"same_{cls.name}"), crm, 5, 2, data[2], tmp_path)
    e, r = (pd.read_csv(tmp_path / "card5" / "crm" / f"{n}_rep2.csv.gz") for n in ("embedding", "referencing"))
    assert list(e["operation"]) == list(r["operation"])


def test_unrestored_database_is_refused(data, tmp_path):
    """Replaying a run without restoring: the same writes no longer change anything."""
    w = replace(load_workloads()["logistics"], n_operations=N_OPS, warmup=0)
    m = loaded(ReferencingModel, data, "unrestored")
    run(m, w, 5, 1, data[2], tmp_path)
    with pytest.raises(RunError, match="restored"):
        run(m, w, 5, 1, data[2], tmp_path)


def test_fake_model_without_database(data, crm, tmp_path):
    summary = run(FakeModel(), crm, 5, 1, data[2], tmp_path, verify=False)
    assert summary["n_operations"] == N_OPS
