"""workloads.yaml must match the article (scenarios, trajectories A and B)."""
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.workloads import OPERATIONS, READS, WRITES, load_workloads  # noqa: E402


@pytest.fixture(scope="module")
def workloads():
    return load_workloads()


def pct(w, op):
    return round(100 * w.operations[op], 6)


def test_every_workload_sums_to_one(workloads):
    for w in workloads.values():
        assert set(w.operations) == set(OPERATIONS)
        assert sum(w.operations.values()) == pytest.approx(1)


def test_scenarios_match_article(workloads):
    # Total writes per scenario (article, table "Fréquences des opérations").
    expected = {"crm": 15, "consultation": 15, "mixed": 40, "logistics": 60, "transactional": 75}
    scenarios = {n: w for n, w in workloads.items() if w.experiment == "S"}
    assert {n: w.write_pct for n, w in scenarios.items()} == expected


def test_trajectory_a_levels_and_ratios(workloads):
    a = [w for w in workloads.values() if w.experiment == "A"]
    assert [w.write_pct for w in a] == list(range(15, 76, 6))
    crm = workloads["crm"]
    assert a[0].operations == pytest.approx(crm.operations)
    for w in a:
        reads = sum(w.operations[op] for op in READS)
        writes = sum(w.operations[op] for op in WRITES)
        for op in READS:   # e.g. R4 keeps 40/85 of the reads
            assert w.operations[op] / reads == pytest.approx(crm.operations[op] / 0.85)
        for op in WRITES:
            assert w.operations[op] / writes == pytest.approx(crm.operations[op] / 0.15)


def test_trajectory_b_matches_article_table(workloads):
    b = [w for w in workloads.values() if w.experiment == "B"]
    assert len(b) == 11
    assert b[0].operations == pytest.approx(workloads["crm"].operations)
    assert b[-1].operations == pytest.approx(workloads["consultation"].operations)
    middle = b[5]   # "Milieu" column of the article's table
    assert [pct(middle, op) for op in OPERATIONS] == [12.5, 22.5, 22.5, 27.5, 10, 3, 2]
    for w in b:
        assert w.write_pct == pytest.approx(15)


def test_invalid_file_is_rejected(tmp_path):
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "workloads.yaml").read_text())
    cfg["scenarios"]["crm"]["get_customer"] = 0.11          # sum = 1.01
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="sum"):
        load_workloads(bad)

    cfg["scenarios"]["crm"]["get_customer"] = 0.10
    cfg["scenarios"]["crm"]["delete_order"] = 0.0           # unknown operation
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="unknown"):
        load_workloads(bad)
