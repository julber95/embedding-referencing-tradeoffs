"""Observed latencies (analysis/observed.py): per-run and per-configuration aggregation,
duplicate workloads, and loud failures on incomplete results."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analysis.observed as obs  # noqa: E402
from bench.workloads import load_workloads  # noqa: E402

N = 20


def write_run(folder, model, workload, rep, latency, experiment="S", n=N):
    d = folder / "card50" / workload
    d.mkdir(parents=True, exist_ok=True)
    ops = ["get_customer", "update_order"] * (n // 2)
    pd.DataFrame({"experiment": experiment, "model": model, "cardinality": 50, "workload": workload,
                  "write_pct": 50.0, "repetition": rep, "operation": ops,
                  "latency_ms": [latency, 3 * latency] * (n // 2), "n_queries": 1}
                 ).to_csv(d / f"{model}_rep{rep}.csv.gz", index=False)
    (d / f"{model}_rep{rep}.json").write_text(json.dumps({
        "experiment": experiment, "model": model, "cardinality": 50, "workload": workload,
        "write_pct": 50.0, "repetition": rep, "seed": 41 + rep, "n_operations": n,
        "throughput_ops_s": 1000.0, "started_at": "2026-12-13T00:00:00+00:00"}))


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(obs, "N_OPS", N)
    for rep in range(1, 6):
        for model, lat in (("embedding", 1.0 + rep / 10), ("referencing", 2.0)):
            write_run(tmp_path, model, "crm", rep, lat)
            write_run(tmp_path, model, "crm_w15", rep, lat, experiment="A")
    return tmp_path


def test_build_aggregates_runs_and_operations(source):
    runs, ops, observed = obs.build({"s": source}, load_workloads())
    assert len(runs) == 20 and len(observed) == 4
    e = observed[(observed.workload == "crm") & (observed.model == "embedding")].iloc[0]
    assert e.mean_ms == pytest.approx(2 * 1.3)          # mean of 1.x and 3 * 1.x, over reps
    assert e.n_repetitions == 5 and e.cv > 0
    r = observed[(observed.workload == "crm") & (observed.model == "referencing")].iloc[0]
    assert r.std_ms == 0 and r.cv == 0
    one = ops[(ops.model == "referencing") & (ops.repetition == 1) & (ops.workload == "crm")]
    assert dict(zip(one.operation, one.mean_ms)) == {"get_customer": 2.0, "update_order": 6.0}
    assert set(observed[observed.workload == "crm_w15"].duplicate_of) == {"crm"}
    assert set(observed[observed.workload == "crm"].duplicate_of) == {""}


def test_duplicate_needs_the_original_in_the_same_source(source):
    for f in source.glob("card50/crm/referencing_rep*"):
        f.unlink()
    _, _, observed = obs.build({"s": source}, load_workloads())
    dup = dict(zip(observed[observed.workload == "crm_w15"].model,
                   observed[observed.workload == "crm_w15"].duplicate_of))
    assert dup == {"embedding": "crm", "referencing": ""}


def test_duplicates_of_workloads_yaml():
    assert obs.duplicates(load_workloads()) == {
        "crm_w15": "crm", "crm_to_consultation_00": "crm",
        "crm_to_consultation_10": "consultation", "crm_r4_to_r5_00": "crm"}


def test_missing_repetition_fails(source):
    for f in source.glob("card50/crm/embedding_rep5.*"):
        f.unlink()
    with pytest.raises(ValueError, match="repetitions"):
        obs.build({"s": source}, load_workloads())


def test_wrong_operation_count_fails(source):
    write_run(source, "embedding", "crm", 1, 1.0, n=N - 2)
    with pytest.raises(ValueError, match="operations"):
        obs.build({"s": source}, load_workloads())
