"""Evaluation of the cost model (analysis/evaluate.py): prediction, write-rule threshold,
tie margin, metrics, tipping intervals, set checks and session drift, on small inputs."""
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analysis.evaluate as ev  # noqa: E402
from bench.workloads import READS, WRITES, load_workloads  # noqa: E402

E, R, H = ev.E, ev.R, ev.H


def test_prediction_is_the_weighted_sum_of_unit_costs():
    assert ev.predict({"a": 0.25, "b": 0.75}, {"a": 2.0, "b": 4.0}) == pytest.approx(3.5)


def test_operation_at_zero_frequency_needs_no_unit_cost():
    assert ev.predict({"a": 1.0, "b": 0.0}, {"a": 2.0}) == pytest.approx(2.0)


def test_missing_unit_cost_fails():
    with pytest.raises(KeyError, match="b"):
        ev.predict({"a": 0.5, "b": 0.5}, {"a": 2.0})


def costs(read, write):
    return {op: read for op in READS} | {op: write for op in WRITES}


def test_write_rule_threshold_hand_computed():
    # E: reads 1, writes 3 -> L_E(w) = 1 + 2w ; R: reads 2, writes 1 -> L_R(w) = 2 - w
    # crossing: 1 + 2w = 2 - w -> w = 1/3 ; E below, R above
    t = ev.threshold({E: ev.read_write_lines(costs(1.0, 3.0)), R: ev.read_write_lines(costs(2.0, 1.0))})
    assert t["theta"] == pytest.approx(1 / 3) and t["crossing"]
    assert (t["model_below"], t["model_above"]) == (E, R)
    table = {(5, E): costs(1.0, 3.0), (5, R): costs(2.0, 1.0)}
    assert ev.write_rule(table, 5, 30) == E and ev.write_rule(table, 5, 40) == R


def test_read_write_lines_are_simple_means():
    c = {op: float(i) for i, op in enumerate(READS + WRITES)}       # reads 0..4, writes 5..7
    assert ev.read_write_lines(c) == (pytest.approx(2.0), pytest.approx(6.0))


def test_write_rule_without_crossing():
    t = ev.threshold({E: (1.0, 1.0), R: (2.0, 3.0)})
    assert math.isnan(t["theta"]) and not t["crossing"]
    assert t["model_below"] == t["model_above"] == E


def test_tie_margin_boundary():
    assert ev.classify({E: 1.0, R: 1.10}) == (E, True)     # exactly 10 % slower: decisive
    assert ev.classify({E: 1.0, R: 1.0999}) == (E, False)  # just under: tie
    assert ev.classify({E: 1.2, R: 1.0, H: 1.15}) == (R, True)
    assert ev.classify({E: 1.2, R: 1.0, H: 1.05}) == (R, False)


def test_exact_tie_fails():
    with pytest.raises(ValueError, match="exact tie"):
        ev.argmin({E: 1.0, R: 1.0})


def test_agreement_excludes_ties_regret_uses_all():
    recs = pd.DataFrame([
        # decisive, right
        {"set": "ER", "method": "m", "recommended": E, "best": E, "decisive": True, "regret": 0.0},
        # decisive, wrong
        {"set": "ER", "method": "m", "recommended": R, "best": E, "decisive": True, "regret": 30.0},
        # tie, wrong: not in the agreement, but in the regret
        {"set": "ER", "method": "m", "recommended": R, "best": E, "decisive": False, "regret": 6.0},
    ])
    m = ev.metrics(recs).iloc[0]
    assert (m.n_configs, m.n_decisive, m.n_ties) == (3, 2, 1)
    assert m.agreement == pytest.approx(50.0)
    assert m.mean_regret == pytest.approx(12.0) and m.max_regret == pytest.approx(30.0)


def test_tipping_intervals():
    steps = pd.DataFrame({"x": [0.2, 0.0, 0.1, 0.3],                 # unordered on purpose
                          "preferred": [R, E, E, E],
                          "tie": [False, False, True, False]})
    out = ev.tipping_intervals(steps)
    assert out == [{"change": True, "x_before": 0.1, "x_after": 0.2, "from_model": E, "to_model": R,
                    "tie_flag": True},
                   {"change": True, "x_before": 0.2, "x_after": 0.3, "from_model": R, "to_model": E,
                    "tie_flag": False}]


def test_tipping_no_change():
    out = ev.tipping_intervals(pd.DataFrame({"x": [0, 1], "preferred": [E, E], "tie": [False, False]}))
    assert len(out) == 1 and not out[0]["change"] and out[0]["from_model"] == out[0]["to_model"] == E


def test_step_positions():
    x = ev.step_positions(load_workloads())
    assert x["crm_w39"] == 39 and x["transactional"] == 75
    assert x["crm_to_consultation_00"] == 0 and x["crm_to_consultation_03"] == pytest.approx(0.3)
    assert x["crm_r4_to_r5_10"] == 1


def observed_rows(source, experiment, models, workloads, cards=(5, 50, 500), ms=1.0, dup=None):
    dup = dup or {}
    return [{"source": source, "experiment": experiment, "cardinality": c, "workload": w, "model": m,
             "write_pct": 15, "duplicate_of": dup.get(w, ""), "mean_ms": ms, "std_ms": 0.1}
            for c in cards for w in workloads for m in models]


def test_set_size_check_fails_loudly():
    c_steps = [f"crm_r4_to_r5_{k:02d}" for k in range(11)]
    full = pd.DataFrame(observed_rows("session2", "C", [E, R, H], c_steps))
    assert len(ev.build_set(full, "C3")) == 99
    with pytest.raises(ValueError, match="expected 33"):
        ev.build_set(full[full.workload != "crm_r4_to_r5_10"], "C3")
    missing_h = full[~((full.workload == "crm_r4_to_r5_05") & (full.model == H) & (full.cardinality == 50))]
    with pytest.raises(ValueError, match="exactly the models"):
        ev.build_set(missing_h, "C3")


def test_drift_factor_and_correction():
    scen = ["crm", "consultation", "mixed", "logistics", "transactional"]
    s1 = pd.DataFrame(observed_rows("session1", "S", [E, R], scen, cards=(50,), ms=1.2))
    anchors = pd.DataFrame(observed_rows("anchors", "S", [E, R], scen, cards=(50,), ms=1.0))
    anchors.loc[0, "mean_ms"] = 0.6                 # ratio 2.0 for one pair, 1.2 for the 9 others
    f, ratios = ev.drift_factor(pd.concat([s1, anchors], ignore_index=True))
    assert len(ratios) == 10 and f == pytest.approx((2.0 + 9 * 1.2) / 10)
    with pytest.raises(ValueError, match="anchor"):
        ev.drift_factor(pd.concat([s1, anchors.iloc[1:]], ignore_index=True))


def test_h_sab_corrects_only_hybrid():
    wl = load_workloads()
    sab = [n for n, w in wl.items() if w.experiment in ("S", "A", "B")]
    exp = {n: wl[n].experiment for n in sab}
    dup = {"crm_w15": "crm", "crm_to_consultation_00": "crm", "crm_to_consultation_10": "consultation"}
    rows = [r | {"experiment": exp[r["workload"]]}
            for r in observed_rows("session1", "S", [E, R], sab, ms=1.0, dup=dup)
            + observed_rows("session2", "S", [H], sab, ms=1.0, dup=dup)]
    d = ev.build_set(pd.DataFrame(rows), "H_SAB", f=1.5)
    assert set(d[d.model == H].observed_ms) == {1.5} 
    assert d[d.model == H].observed_std_ms.tolist() == pytest.approx([0.15] * 81)
    assert set(d[d.model != H].observed_ms) == {1.0}
    assert d.in_metrics.sum() == 72 * 3
