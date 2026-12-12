"""Calibration (analysis/calibrate.py): each operation alone, same read-only warm-up for
every operation, restore before every run, contract 3 output and the unit_costs table.
The full loop needs a real MongoDB ($out in restore): those tests run with MONGO_URI."""
import json
import os
import sys
from pathlib import Path

import mongomock
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from generate import generate, write_jsonl  # noqa: E402

from analysis.calibrate import (UNIT_COST_COLUMNS, calibrate, calibration_paths,  # noqa: E402
                                calibration_run, calibration_sequence, pending_runs, plan, unit_costs)
from bench.runner import COLUMNS  # noqa: E402
from bench.sequence import DatasetIndex  # noqa: E402
from bench.workloads import OPERATIONS, READS, WRITES  # noqa: E402
from models import MODELS  # noqa: E402

N, WARMUP = 40, 20
PREFIX = "test_calibrate"
needs_mongo = pytest.mark.skipif(not os.environ.get("MONGO_URI"), reason="needs a real MongoDB: set MONGO_URI")


@pytest.fixture(scope="module")
def data():
    customers, orders = generate(200, 5, seed=42)
    return customers, orders, DatasetIndex.from_records(customers, orders)


# --- pure functions / mongomock ----------------------------------------------------

def test_warmup_is_read_only_uniform_and_shared_by_every_operation(data):
    index = data[2]
    seqs = {op: calibration_sequence(op, 42, index, N, 400) for op in OPERATIONS}
    warmups = [s.warmup for s in seqs.values()]
    assert all(w == warmups[0] for w in warmups)
    assert all(op.name in READS for op in warmups[0]) and len(warmups[0]) == 400
    counts = pd.Series([op.name for op in warmups[0]]).value_counts()
    assert set(counts.index) == set(READS) and counts.nunique() == 1   # 400 / 4 reads each
    assert calibration_sequence("get_order", 43, index, N, 400).warmup != warmups[0]


def test_measured_part_is_the_operation_alone(data):
    for op in OPERATIONS:
        seq = calibration_sequence(op, 42, data[2], N, WARMUP)
        assert len(seq.measured) == N and {o.name for o in seq.measured} == {op}


def test_plan_order_and_model_alternation():
    runs = plan([5, 50], [1, 2], list(OPERATIONS), ["embedding", "referencing", "hybrid"])
    assert len(runs) == 2 * 2 * len(OPERATIONS) * 3
    assert runs[:3] == [(5, 1, OPERATIONS[0], m) for m in ("embedding", "referencing", "hybrid")]
    k = len(OPERATIONS) * 3
    assert runs[k:k + 3] == [(5, 2, OPERATIONS[0], m) for m in ("hybrid", "referencing", "embedding")]
    assert runs[2 * k][0] == 50


@pytest.mark.parametrize("operation", OPERATIONS)
def test_run_output_follows_contract_3(data, tmp_path, operation):
    customers, orders, index = data
    m = MODELS["referencing"](mongomock.MongoClient()[f"cal_{operation}"])
    m.load(customers, orders)
    s = calibration_run(m, operation, 5, 2, index, N, WARMUP, tmp_path)
    csv_path, json_path = calibration_paths(tmp_path, 5, operation, "referencing", 2)
    assert csv_path == tmp_path / "raw" / "card5" / operation / "referencing_rep2.csv.gz"
    df = pd.read_csv(csv_path)
    assert list(df.columns) == COLUMNS and len(df) == N
    assert (df["experiment"] == "CAL").all() and (df["workload"] == f"only_{operation}").all()
    assert (df["write_pct"] == (100 if operation in WRITES else 0)).all()
    assert (df["operation"] == operation).all() and (df["repetition"] == 2).all()
    assert s["seed"] == 43 and s["warmup"] == WARMUP and s["n_operations"] == N
    assert json.loads(json_path.read_text()) == s


def synthetic_run(raw, card, model, op, rep, latencies, n_queries):
    path = raw / f"card{card}" / op / f"{model}_rep{rep}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"experiment": "CAL", "model": model, "cardinality": card, "workload": f"only_{op}",
                  "write_pct": 0, "repetition": rep, "operation": op, "latency_ms": latencies,
                  "n_queries": n_queries}).to_csv(path, index=False)


def test_unit_costs_aggregation(tmp_path):
    raw = tmp_path / "raw"
    synthetic_run(raw, 5, "embedding", "get_order", 1, [1.0, 2.0, 3.0, 4.0], 1)   # mean 2.5
    synthetic_run(raw, 5, "embedding", "get_order", 2, [5.0, 6.0, 7.0, 8.0], 1)   # mean 6.5
    synthetic_run(raw, 5, "embedding", "get_customer", 1, [1.0, 1.0], [1, 2])
    synthetic_run(raw, 50, "hybrid", "add_order", 1, [9.0], 3)
    t = unit_costs(raw)
    assert list(t.columns) == UNIT_COST_COLUMNS and len(t) == 3
    # sorted by cardinality, model, then the order of OPERATIONS
    assert list(t["operation"]) == ["get_customer", "get_order", "add_order"]
    r = t.set_index(["cardinality", "model", "operation"]).loc[(5, "embedding", "get_order")]
    assert r["mean_ms"] == 4.5 and r["median_ms"] == 4.5
    assert r["p95_ms"] == pytest.approx(pd.Series(range(1, 9)).quantile(0.95))
    assert r["std_rep_mean_ms"] == pytest.approx(pd.Series([2.5, 6.5]).std())
    assert r["n_repetitions"] == 2 and r["n_ops"] == 8 and r["mean_n_queries"] == 1
    assert t.set_index("operation").loc["get_customer", "mean_n_queries"] == 1.5
    assert pd.isna(t.set_index("operation").loc["add_order", "std_rep_mean_ms"])


def test_existing_outputs_refused_without_resume(tmp_path):
    runs = plan([5], [1], ["get_order", "add_order"], ["embedding"])
    for f in calibration_paths(tmp_path, 5, "get_order", "embedding", 1):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
    with pytest.raises(SystemExit, match="--resume"):
        pending_runs(runs, tmp_path, resume=False)
    todo, existing = pending_runs(runs, tmp_path, resume=True)
    assert todo == [(5, 1, "add_order", "embedding")] and existing == [(5, 1, "get_order", "embedding")]


# --- real MongoDB --------------------------------------------------------------------

@pytest.fixture(scope="module")
def mongo(tmp_path_factory, data):
    from pymongo import MongoClient
    customers, orders, _ = data
    root = tmp_path_factory.mktemp("data")
    (root / "card5").mkdir()
    write_jsonl(root / "card5" / "customers.jsonl", customers)
    write_jsonl(root / "card5" / "orders.jsonl", orders)
    (root / "card5" / "meta.json").write_text(json.dumps({"n_orders": len(orders), "seed": 42}))
    client = MongoClient(os.environ["MONGO_URI"], w=1)
    yield client, root
    for name in client.list_database_names():
        if name.startswith(PREFIX):
            client.drop_database(name)


@needs_mongo
def test_full_calibration_on_real_mongodb(mongo, data, tmp_path):
    client, root = mongo
    models = ["embedding", "referencing", "hybrid"]
    runs = plan([5], [1, 2], list(OPERATIONS), models)
    todo, _ = pending_runs(runs, tmp_path, resume=False)
    # restore before every run: writes are replayed by 2 repetitions x 3 models on the same
    # databases, verify=True (inside calibration_run) raises if one changes != 1 document
    calibrate(client, todo, models, N, WARMUP, root, tmp_path, PREFIX)

    files = sorted((tmp_path / "raw").glob("card*/*/*.csv.gz"))
    assert len(files) == len(runs)
    df = pd.concat(pd.read_csv(f) for f in files)
    assert list(df.columns) == COLUMNS and len(df) == len(runs) * N
    assert (tmp_path / "raw" / "environment.json").exists()
    assert len(pd.read_csv(tmp_path / "raw" / "runs.csv")) == len(runs)
    t = pd.read_csv(tmp_path / "unit_costs.csv")
    assert len(t) == len(OPERATIONS) * len(models)
    assert (t["n_repetitions"] == 2).all() and (t["n_ops"] == 2 * N).all() and (t["mean_ms"] > 0).all()

    # the last run left its writes in the database: here the last one is add_order on
    # the model that ends repetition 2 (reversed order) -> N new orders, all effective
    last = todo[-1]
    assert last[2] == OPERATIONS[-1] == "add_order" and last[3] == "embedding"
    m = MODELS["embedding"](client[f"{PREFIX}_embedding_card5"])
    assert m.get_order(data[2].max_order_id + N) is not None
    assert m.get_order(data[2].max_order_id + N + 1) is None

    # --resume: nothing left to do; without it: refused
    with pytest.raises(SystemExit):
        pending_runs(runs, tmp_path, resume=False)
    todo2, existing = pending_runs(runs, tmp_path, resume=True)
    assert todo2 == [] and len(existing) == len(runs)


@needs_mongo
def test_resume_executes_only_missing_runs(mongo, tmp_path):
    client, root = mongo
    runs = plan([5], [1], ["get_customer", "update_order"], ["referencing"])
    calibrate(client, runs[:1], ["referencing"], N, WARMUP, root, tmp_path, PREFIX)
    first = calibration_paths(tmp_path, 5, "get_customer", "referencing", 1)[1]
    stamp = first.read_text()
    todo, existing = pending_runs(runs, tmp_path, resume=True)
    assert existing == runs[:1] and todo == runs[1:]
    calibrate(client, todo, ["referencing"], N, WARMUP, root, tmp_path, PREFIX)
    assert first.read_text() == stamp   # completed run not re-executed
    assert len(pd.read_csv(tmp_path / "unit_costs.csv")) == 2

