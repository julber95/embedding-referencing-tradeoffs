"""workloads.yaml must match the article (scenarios, trajectories A and B) and trajectory C."""
import sys
from collections import Counter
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


def test_workload_count(workloads):
    counts = Counter(w.experiment for w in workloads.values())
    assert counts == {"S": 5, "A": 11, "B": 11, "C": 11} and len(workloads) == 38


def test_r5_is_absent_from_scenarios_a_and_b(workloads):
    """R5 was added after the 810 runs of results/raw/: those 27 workloads do not use it."""
    for w in workloads.values():
        if w.experiment in ("S", "A", "B"):
            assert w.operations["get_recent_orders"] == 0, w.name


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
    assert [pct(middle, op) for op in OPERATIONS] == [12.5, 22.5, 22.5, 27.5, 0, 10, 3, 2]
    for w in b:
        assert w.write_pct == pytest.approx(15)


def test_trajectory_c_moves_r4_to_r5(workloads):
    c = [w for w in workloads.values() if w.experiment == "C"]
    assert [w.name for w in c] == [f"crm_r4_to_r5_{k:02d}" for k in range(11)]
    crm = workloads["crm"].operations
    assert c[0].operations == crm
    assert pct(c[-1], "get_customer_with_orders") == 0 and pct(c[-1], "get_recent_orders") == 40
    for k, w in enumerate(c):
        assert pct(w, "get_customer_with_orders") == pytest.approx(40 - 4 * k)
        assert pct(w, "get_recent_orders") == pytest.approx(4 * k)
        assert w.operations["get_customer_with_orders"] + w.operations["get_recent_orders"] == pytest.approx(0.40)
        for op in set(OPERATIONS) - {"get_customer_with_orders", "get_recent_orders"}:
            assert w.operations[op] == crm[op], (w.name, op)
        assert w.write_pct == pytest.approx(15)


@pytest.mark.parametrize("change, message", [
    ({"from_op": "delete_order"}, "unknown operation"),
    ({"to_op": "get_recnt_orders"}, "unknown operation"),
    ({"to_op": "get_customer_with_orders"}, "both"),
    ({"steps": 1}, "at least 2 steps"),
    ({"steps": 5.5}, "at least 2 steps"),
    ({"base": "crmm"}, "unknown base"),
    ({"from_op": "get_recent_orders", "to_op": "get_order"}, "frequency 0"),
    ({"kind": "shfit"}, "unknown kind"),
])
def test_invalid_shift_is_rejected(tmp_path, change, message):
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "workloads.yaml").read_text())
    cfg["trajectories"]["C"].update(change)
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=message):
        load_workloads(bad)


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
