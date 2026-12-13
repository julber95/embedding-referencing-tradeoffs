"""Figures of the article (analysis/figures.py), on tiny synthetic CSVs: every figure writes a
non-empty PDF, missing inputs fail loudly, and each model keeps one colour everywhere."""
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.markers import MarkerStyle
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analysis.figures as figs  # noqa: E402
from bench.workloads import OPERATIONS, load_workloads  # noqa: E402

CARDS = (5, 50, 500)
SOURCE = {("S", "hybrid"): "session2", ("A", "hybrid"): "session2", ("B", "hybrid"): "session2"}


@pytest.fixture
def unit_costs():
    return pd.DataFrame([dict(cardinality=c, model=m, operation=op, mean_ms=0.1 * (k + 1) + c / 1000,
                              std_rep_mean_ms=0.01, p99_ms=1.0)
                         for c in CARDS for m in figs.MODELS for k, op in enumerate(OPERATIONS)])


def _configs():
    """(source, experiment, model) of the real study: E/R session 1 on S/A/B, H session 2 on
    S/A/B, E/R/H session 2 on C."""
    for exp in "SAB":
        yield "session1", exp, "embedding"
        yield "session1", exp, "referencing"
        yield "session2", exp, "hybrid"
    for m in figs.MODELS:
        yield "session2", "C", m


@pytest.fixture
def observed():
    workloads = load_workloads()
    rows = []
    for source, exp, model in _configs():
        for w in workloads.values():
            if w.experiment != exp:
                continue
            for c in CARDS:
                mean = 0.2 + c / 1000 + 0.001 * w.write_pct
                rows.append(dict(source=source, experiment=exp, cardinality=c, workload=w.name,
                                 model=model, write_pct=w.write_pct, duplicate_of=None,
                                 mean_ms=mean, std_ms=0.02, p95_ms=2 * mean, p99_ms=3 * mean,
                                 throughput_ops_s=1000.0))
    return pd.DataFrame(rows)


@pytest.fixture
def predictions(observed):
    steps = figs.trajectory_steps("B") | figs.trajectory_steps("C")
    pred = observed.copy()
    pred["set"] = ["C3" if e == "C" else ("ER" if s == "session1" else "H_SAB")
                   for s, e in zip(pred["source"], pred["experiment"])]
    pred["x"] = [p if e in "SA" else steps[w]
                 for p, e, w in zip(pred["write_pct"], pred["experiment"], pred["workload"])]
    pred["observed_ms"] = pred["mean_ms"]
    pred["observed_std_ms"] = pred["std_ms"]
    pred["predicted_ms"] = 1.05 * pred["mean_ms"]
    pred["error_ms"] = pred["predicted_ms"] - pred["observed_ms"]
    pred["rel_error"] = pred["error_ms"] / pred["observed_ms"]
    pred["in_metrics"] = True
    return pred[figs.PREDICTION_COLUMNS]


def _pdf_ok(path: Path):
    assert path.is_file() and path.stat().st_size > 1000
    assert path.read_bytes()[:5] == b"%PDF-"


def test_fig_operations(tmp_path, unit_costs):
    figs.fig_operations(unit_costs, tmp_path / "ops.pdf", preview=tmp_path / "png")
    _pdf_ok(tmp_path / "ops.pdf")
    assert (tmp_path / "png" / "ops.png").stat().st_size > 0


def test_fig_scenarios(tmp_path, observed):
    figs.fig_scenarios(observed, tmp_path / "s.pdf")
    _pdf_ok(tmp_path / "s.pdf")


@pytest.mark.parametrize("fn", [figs.fig_trajectory_A, figs.fig_trajectory_B, figs.fig_trajectory_C])
def test_fig_trajectories(tmp_path, observed, predictions, fn):
    fn(observed, predictions, tmp_path / "t.pdf")
    _pdf_ok(tmp_path / "t.pdf")


def test_fig_pred_vs_obs(tmp_path, predictions):
    figs.fig_pred_vs_obs(predictions, tmp_path / "p.pdf")
    _pdf_ok(tmp_path / "p.pdf")


def test_cli_writes_every_figure(tmp_path, unit_costs, observed, predictions):
    for name, frame in (("u.csv", unit_costs), ("o.csv", observed), ("p.csv", predictions)):
        frame.to_csv(tmp_path / name, index=False)
    figs.main(["--out", str(tmp_path / "out"), "--unit-costs", str(tmp_path / "u.csv"),
               "--observed", str(tmp_path / "o.csv"), "--predictions", str(tmp_path / "p.csv")])
    for name in figs.FIGURES:
        _pdf_ok(tmp_path / "out" / f"fig_{name}.pdf")


def test_missing_predictions_fails(tmp_path, unit_costs, observed):
    unit_costs.to_csv(tmp_path / "u.csv", index=False)
    observed.to_csv(tmp_path / "o.csv", index=False)
    with pytest.raises(FileNotFoundError, match="predictions file"):
        figs.main(["--out", str(tmp_path / "out"), "--observed", str(tmp_path / "o.csv"),
                   "--unit-costs", str(tmp_path / "u.csv"),
                   "--predictions", str(tmp_path / "absent.csv")])
    assert not (tmp_path / "out").exists()


def test_figures_without_predictions_need_no_file(tmp_path, unit_costs, observed):
    unit_costs.to_csv(tmp_path / "u.csv", index=False)
    observed.to_csv(tmp_path / "o.csv", index=False)
    figs.main(["--out", str(tmp_path / "out"), "--observed", str(tmp_path / "o.csv"),
               "--unit-costs", str(tmp_path / "u.csv"), "--predictions", str(tmp_path / "absent.csv"),
               "--figures", "operations", "scenarios"])
    _pdf_ok(tmp_path / "out" / "fig_operations.pdf")


def test_wrong_prediction_columns_fail(tmp_path, predictions):
    predictions.drop(columns="in_metrics").to_csv(tmp_path / "p.csv", index=False)
    with pytest.raises(ValueError, match="columns"):
        figs.load_predictions(tmp_path / "p.csv")


def test_missing_model_fails(tmp_path, unit_costs, observed, predictions):
    with pytest.raises(ValueError, match="hybrid"):
        figs.fig_operations(unit_costs[unit_costs["model"] != "hybrid"], tmp_path / "x.pdf")
    with pytest.raises(ValueError, match="hybrid"):
        figs.fig_scenarios(observed[observed["model"] != "hybrid"], tmp_path / "x.pdf")
    with pytest.raises(ValueError, match="C3"):
        figs.fig_trajectory_C(observed, predictions[predictions["set"] != "C3"], tmp_path / "x.pdf")


def _artist_colours(fig):
    colours = set()
    for ax in fig.axes:
        for line in ax.get_lines():
            if line.get_linestyle() != "None":
                colours.add(mcolors.to_hex(line.get_color()))
            if line.get_marker() not in ("None", "", None):  # markers (and error-bar caps)
                colours.add(mcolors.to_hex(line.get_markeredgecolor()))
                if MarkerStyle(line.get_marker()).is_filled():
                    colours.add(mcolors.to_hex(line.get_markerfacecolor()))
        for patch in ax.patches:
            colours.add(mcolors.to_hex(patch.get_facecolor()))
            colours.add(mcolors.to_hex(patch.get_edgecolor()))
        for coll in ax.collections:
            for c in coll.get_facecolors():
                colours.add(mcolors.to_hex(c))
    return colours


def test_model_colours_are_fixed_and_shared(tmp_path, monkeypatch, unit_costs, observed, predictions):
    """Each model has one colour, distinct from the others, and every figure draws its data
    with those colours only (plus white and the neutral greys)."""
    assert len(set(figs.COLOURS.values())) == len(figs.MODELS)
    assert set(figs.COLOURS) == set(figs.MODELS) == set(figs.MARKERS) == set(figs.HATCHES)
    captured = []

    def capture(fig, out, preview):
        captured.append(_artist_colours(fig))
        plt.close(fig)

    monkeypatch.setattr(figs, "_save", capture)
    figs.fig_operations(unit_costs, tmp_path / "1.pdf")
    figs.fig_scenarios(observed, tmp_path / "2.pdf")
    figs.fig_trajectory_C(observed, predictions, tmp_path / "5.pdf")
    neutral = {"#ffffff", figs.TEXT, figs.TEXT_2, "#efefef", "#000000"}
    for colours in captured:
        data_colours = colours - neutral
        assert data_colours <= set(figs.COLOURS.values()), data_colours
        assert data_colours == set(figs.COLOURS.values())
