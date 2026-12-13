"""Figures of the article (P3): vector PDFs sized for one column of a two-column A4 page.

Inputs:
    results/calibration/unit_costs.csv   unit cost t_i per (cardinality, model, operation)
    results/analysis/observed.csv        observed latencies (analysis/observed.py)
    results/analysis/predictions.csv     predicted latencies (analysis/evaluate.py), needed
                                         by the trajectory and prediction figures only

Figures (in --out, default figures/):
    fig_operations.pdf     unit cost of each operation, per cardinality
    fig_scenarios.pdf      mean and P99 latency of the 5 scenarios, per cardinality
    fig_trajectory_A.pdf   observed and predicted latency vs write share (E, R; H session 2)
    fig_trajectory_B.pdf   same vs step t from CRM to Consultation
    fig_trajectory_C.pdf   E, R, H vs step t from CRM to R5 instead of R4 (all session 2)
    fig_pred_vs_obs.pdf    predicted vs observed latency (sets ER and C3)

Every model keeps the same colour, marker and hatch in every figure. H's runs of S, A and B
come from the second measurement session (about 6 % faster than session 1, where E and R
were measured): next to E and R they are drawn hollow and labelled "H (session 2)".
Missing data (a model or a cardinality absent, no predictions file) makes the script fail.

    uv run python -m analysis.figures                                  # every figure
    uv run python -m analysis.figures --figures operations scenarios   # no predictions needed
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter  # noqa: E402

from bench.workloads import OPERATIONS, SHORT, load_workloads  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
UNIT_COSTS = ROOT / "results" / "calibration" / "unit_costs.csv"
OBSERVED = ROOT / "results" / "analysis" / "observed.csv"
PREDICTIONS = ROOT / "results" / "analysis" / "predictions.csv"
OUT = ROOT / "figures"

PREDICTION_COLUMNS = ["set", "source", "experiment", "cardinality", "workload", "model", "x",
                      "observed_ms", "observed_std_ms", "predicted_ms", "error_ms", "rel_error",
                      "in_metrics"]

CM = 1 / 2.54
COLUMN_WIDTH = 8.6 * CM
CARDINALITIES = (5, 50, 500)
MODELS = ("embedding", "referencing", "hybrid")
# Categorical slots 1-3 of the dataviz reference palette (validated all-pairs for CVD);
# marker and hatch keep the models apart in grey print.
COLOURS = {"embedding": "#257de0", "referencing": "#f47230", "hybrid": "#00b894"}
MARKERS = {"embedding": "o", "referencing": "s", "hybrid": "^"}
HATCHES = {"embedding": "", "referencing": "////", "hybrid": "...."}
LABELS = {"embedding": "E (embedding)", "referencing": "R (referencing)", "hybrid": "H (hybride)"}
LABEL_H_SESSION2 = "H (session 2)"
CARD_MARKERS = {5: "o", 50: "s", 500: "D"}
SCENARIOS = {"crm": "CRM", "consultation": "Consult.", "mixed": "Mixte", "logistics": "Logist.",
             "transactional": "Transac."}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

RC = {
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "font.family": "DejaVu Sans",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6, "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "legend.handlelength": 2.2, "legend.columnspacing": 1.2,
    "lines.linewidth": 1.1, "lines.markersize": 3.6, "errorbar.capsize": 1.5,
    "hatch.linewidth": 0.5, "savefig.dpi": 300,
}


def _comma(value, _pos=None) -> str:
    """French decimal comma, no trailing zeros."""
    return f"{value:g}".replace(".", ",").replace("-", "−")


COMMA = FuncFormatter(_comma)


def _style(ax, x_formatter=True):
    ax.yaxis.set_major_formatter(COMMA)
    if x_formatter:
        ax.xaxis.set_major_formatter(COMMA)
    ax.tick_params(axis="both", which="both", pad=1.5)


def _require(frame: pd.DataFrame, what: str, **keys) -> pd.DataFrame:
    """Rows of `frame` matching `keys`; fail if there are none."""
    mask = np.ones(len(frame), dtype=bool)
    for k, v in keys.items():
        mask &= frame[k].to_numpy() == v
    rows = frame[mask]
    if rows.empty:
        raise ValueError(f"{what}: no data for {keys}")
    return rows


def _save(fig, out: Path, preview: Path | None):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    if preview is not None:
        preview.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview / (out.stem + ".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# --------------------------------------------------------------------------- inputs

def load_predictions(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"predictions file {path} not found: run `uv run python -m analysis.evaluate` first "
            "(or pass --predictions)")
    pred = pd.read_csv(path)
    if list(pred.columns) != PREDICTION_COLUMNS:
        raise ValueError(f"{path}: columns {list(pred.columns)}, expected {PREDICTION_COLUMNS}")
    if pred["in_metrics"].dtype != bool:
        raise ValueError(f"{path}: column in_metrics must be True/False")
    return pred


def trajectory_steps(experiment: str) -> dict[str, float]:
    """workload name -> step t in [0, 1] for trajectory B or C (from workloads.yaml)."""
    names = [w.name for w in load_workloads().values() if w.experiment == experiment]
    if len(names) < 2:
        raise ValueError(f"trajectory {experiment}: fewer than 2 workloads in workloads.yaml")
    return {name: k / (len(names) - 1) for k, name in enumerate(names)}


def observed_curve(observed: pd.DataFrame, source: str, experiment: str, model: str,
                   cardinality: int) -> pd.DataFrame:
    """Observed points of a trajectory, with x = write % (A) or step t (B, C), sorted by x."""
    rows = _require(observed, f"observed trajectory {experiment}", source=source,
                    experiment=experiment, model=model, cardinality=cardinality).copy()
    if experiment == "A":
        rows["x"] = rows["write_pct"]
    else:
        steps = trajectory_steps(experiment)
        unknown = set(rows["workload"]) - set(steps)
        if unknown:
            raise ValueError(f"trajectory {experiment}: unknown workloads {sorted(unknown)}")
        rows["x"] = rows["workload"].map(steps)
    return rows.sort_values("x")


def predicted_curve(pred: pd.DataFrame, set_: str, experiment: str, model: str,
                    cardinality: int) -> pd.DataFrame:
    """Every predicted point of a trajectory (duplicates included), sorted by x."""
    return _require(pred, f"predictions set {set_}", set=set_, experiment=experiment,
                    model=model, cardinality=cardinality).sort_values("x")


# --------------------------------------------------------------------------- figure 1

def fig_operations(unit_costs: pd.DataFrame, out: Path, preview: Path | None = None):
    """Unit cost t_i of each operation (R1-R5, W1-W3), E/R/H, one panel per cardinality."""
    with plt.rc_context(RC):
        fig, axes = plt.subplots(len(CARDINALITIES), 1, figsize=(COLUMN_WIDTH, 9.2 * CM),
                                 sharex=True)
        x = np.arange(len(OPERATIONS))
        width = 0.27
        for ax, card in zip(axes, CARDINALITIES):
            for k, model in enumerate(MODELS):
                rows = _require(unit_costs, "unit costs", cardinality=card, model=model)
                rows = rows.set_index("operation")
                missing = set(OPERATIONS) - set(rows.index)
                if missing:
                    raise ValueError(f"unit costs C={card} {model}: missing {sorted(missing)}")
                rows = rows.loc[list(OPERATIONS)]
                ax.bar(x + (k - 1) * width, rows["mean_ms"], width, color=COLOURS[model],
                       hatch=HATCHES[model], edgecolor="white", linewidth=0.4,
                       yerr=rows["std_rep_mean_ms"],
                       error_kw=dict(elinewidth=0.6, capsize=1.2, ecolor=TEXT))
            ax.axvline(4.5, color=TEXT_2, linewidth=0.5, linestyle=(0, (2, 2)))
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            _style(ax, x_formatter=False)
            ax.text(0.01, 0.97, f"C = {card}", transform=ax.transAxes, ha="left", va="top",
                    fontweight="bold", color=TEXT)
        axes[-1].set_xticks(x, [SHORT[op] for op in OPERATIONS])
        axes[-1].set_xlim(-0.6, len(OPERATIONS) - 0.4)
        axes[0].text(2.0, 1.0, "lectures", transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom", color=TEXT_2, fontsize=6.5)
        axes[0].text(6.0, 1.0, "écritures", transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom", color=TEXT_2, fontsize=6.5)
        fig.supylabel("Coût unitaire moyen (ms)", fontsize=7.5, x=0.01)
        handles = [Patch(facecolor=COLOURS[m], hatch=HATCHES[m], edgecolor="white",
                         label=LABELS[m]) for m in MODELS]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 1.0), ncol=3,
                   handlelength=1.6, borderaxespad=0)
        fig.tight_layout(h_pad=0.6)
        _save(fig, Path(out), preview)


# --------------------------------------------------------------------------- figure 2

def _scenario_bars(ax, observed, card, column, err_column):
    x = np.arange(len(SCENARIOS))
    width = 0.27
    for k, (model, source) in enumerate((("embedding", "session1"), ("referencing", "session1"),
                                         ("hybrid", "session2"))):
        rows = _require(observed, "observed scenarios", source=source, experiment="S",
                        model=model, cardinality=card).set_index("workload")
        missing = set(SCENARIOS) - set(rows.index)
        if missing:
            raise ValueError(f"observed scenarios C={card} {model}: missing {sorted(missing)}")
        rows = rows.loc[list(SCENARIOS)]
        session2 = model == "hybrid"
        ax.bar(x + (k - 1) * width, rows[column], width,
               color="white" if session2 else COLOURS[model],
               edgecolor=COLOURS[model] if session2 else "white",
               hatch=HATCHES[model], linewidth=0.7 if session2 else 0.4,
               yerr=None if err_column is None else rows[err_column],
               error_kw=dict(elinewidth=0.6, capsize=1.2, ecolor=TEXT))
    ax.set_xticks(x, list(SCENARIOS.values()), rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(SCENARIOS) - 0.4)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    _style(ax, x_formatter=False)


def fig_scenarios(observed: pd.DataFrame, out: Path, preview: Path | None = None):
    """Mean latency (± std of the 5 repetitions) and P99 of the 5 scenarios, per cardinality:
    E and R from session 1, H from session 2 (hollow)."""
    with plt.rc_context(RC):
        fig, axes = plt.subplots(len(CARDINALITIES), 2, figsize=(COLUMN_WIDTH, 11.0 * CM),
                                 sharex=True)
        for row, card in enumerate(CARDINALITIES):
            _scenario_bars(axes[row, 0], observed, card, "mean_ms", "std_ms")
            _scenario_bars(axes[row, 1], observed, card, "p99_ms", None)
            axes[row, 0].set_ylabel(f"C = {card}\nlatence (ms)", color=TEXT)
        axes[0, 0].set_title("Moyenne ± écart-type", color=TEXT)
        axes[0, 1].set_title("P99", color=TEXT)
        handles = [Patch(facecolor=COLOURS[m], hatch=HATCHES[m], edgecolor="white",
                         label=LABELS[m]) for m in ("embedding", "referencing")]
        handles.append(Patch(facecolor="white", edgecolor=COLOURS["hybrid"],
                             hatch=HATCHES["hybrid"], label=LABEL_H_SESSION2))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
                   handlelength=1.6, borderaxespad=0)
        fig.tight_layout(h_pad=0.5, w_pad=0.8)
        _save(fig, Path(out), preview)


# --------------------------------------------------------------------------- figures 3-5

def _observed_line(ax, rows, model, session2_light=False):
    if session2_light:
        ax.errorbar(rows["x"], rows["mean_ms"], yerr=rows["std_ms"], color=COLOURS[model],
                    marker=MARKERS[model], markerfacecolor="white", linestyle=(0, (1, 1.2)),
                    linewidth=0.8, elinewidth=0.5, markersize=3.2, zorder=2)
    else:
        ax.errorbar(rows["x"], rows["mean_ms"], yerr=rows["std_ms"], color=COLOURS[model],
                    marker=MARKERS[model], markeredgecolor="white", markeredgewidth=0.4,
                    linestyle="-", elinewidth=0.6, zorder=3)


def _predicted_line(ax, rows, model):
    ax.plot(rows["x"], rows["predicted_ms"], color=COLOURS[model], linestyle=(0, (4, 2)),
            linewidth=0.9, zorder=4)


def _trajectory(observed, pred, out, preview, *, experiment, set_, models, xlabel,
                h_session2=False, xticks=None, xtick_labels=None):
    with plt.rc_context(RC):
        fig, axes = plt.subplots(len(CARDINALITIES), 1, figsize=(COLUMN_WIDTH, 10.6 * CM),
                                 sharex=True)
        source = "session2" if set_ == "C3" else "session1"
        for ax, card in zip(axes, CARDINALITIES):
            if h_session2:
                _observed_line(ax, observed_curve(observed, "session2", experiment, "hybrid", card),
                               "hybrid", session2_light=True)
            for model in models:
                _observed_line(ax, observed_curve(observed, source, experiment, model, card), model)
                _predicted_line(ax, predicted_curve(pred, set_, experiment, model, card), model)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            _style(ax)
            ax.set_title(f"C = {card}", loc="left", fontweight="bold", color=TEXT, pad=2)
        if xticks is not None:
            axes[-1].set_xticks(xticks)
        if xtick_labels is not None:
            axes[-1].set_xticklabels(xtick_labels)
        axes[-1].set_xlabel(xlabel)
        fig.supylabel("Latence moyenne (ms)", fontsize=7.5, x=0.01)
        models_h = [Line2D([], [], color=COLOURS[m], marker=MARKERS[m], markeredgecolor="white",
                           markeredgewidth=0.4, label=LABELS[m].split(" ")[0]) for m in models]
        if h_session2:
            models_h.append(Line2D([], [], color=COLOURS["hybrid"], marker=MARKERS["hybrid"],
                                   markerfacecolor="white", linestyle=(0, (1, 1.2)),
                                   linewidth=0.8, label=LABEL_H_SESSION2))
        styles_h = [Line2D([], [], color=TEXT_2, linestyle="-", marker="o", markersize=2.5,
                           label="observé (± écart-type)"),
                    Line2D([], [], color=TEXT_2, linestyle=(0, (4, 2)), linewidth=0.9,
                           label="prédit ($\\sum p_i t_i$)")]
        # legend columns fill top to bottom: row 1 = the models, row 2 = observed / predicted
        handles = [h for pair in zip(models_h, styles_h + [None]) for h in pair if h is not None]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 1.0), ncol=3,
                   borderaxespad=0, columnspacing=1.0, handlelength=2.0)
        fig.tight_layout(h_pad=0.5)
        _save(fig, Path(out), preview)


def fig_trajectory_A(observed, pred, out, preview=None, h_session2=True):
    """Trajectory A: latency vs write share, E and R (session 1), observed and predicted."""
    _trajectory(observed, pred, out, preview, experiment="A", set_="ER",
                models=("embedding", "referencing"), h_session2=h_session2,
                xlabel="Part des écritures (%)", xticks=range(15, 76, 12))


def fig_trajectory_B(observed, pred, out, preview=None, h_session2=True):
    """Trajectory B: latency vs step t from CRM (0) to Consultation (1)."""
    _trajectory(observed, pred, out, preview, experiment="B", set_="ER",
                models=("embedding", "referencing"), h_session2=h_session2,
                xlabel="Étape t  (0 = CRM, 1 = Consultation)", xticks=np.linspace(0, 1, 6))


def fig_trajectory_C(observed, pred, out, preview=None):
    """Trajectory C: E, R, H (all session 2) vs step t, R4 replaced by R5."""
    _trajectory(observed, pred, out, preview, experiment="C", set_="C3", models=MODELS,
                xlabel="Étape t  (0 = CRM, 1 = R5 au lieu de R4 pour 40 %)",
                xticks=np.linspace(0, 1, 6))


# --------------------------------------------------------------------------- figure 6

def fig_pred_vs_obs(pred: pd.DataFrame, out: Path, preview: Path | None = None):
    """Predicted vs observed mean latency, sets ER and C3, rows counted in the metrics only."""
    rows = pred[pred["set"].isin(["ER", "C3"]) & pred["in_metrics"]]
    for set_ in ("ER", "C3"):
        _require(rows, "predictions in metrics", set=set_)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 7.4 * CM))
        lo = 0.85 * min(rows["observed_ms"].min(), rows["predicted_ms"].min())
        hi = 1.15 * max(rows["observed_ms"].max(), rows["predicted_ms"].max())
        diag = np.geomspace(lo, hi, 50)
        ax.fill_between(diag, 0.9 * diag, 1.1 * diag, color="#efefef", linewidth=0, zorder=0)
        ax.plot(diag, diag, color=TEXT_2, linewidth=0.6, zorder=1)
        for model in MODELS:
            for card in CARDINALITIES:
                sub = _require(rows, "predictions in metrics", model=model, cardinality=card)
                ax.scatter(sub["observed_ms"], sub["predicted_ms"], s=11,
                           marker=CARD_MARKERS[card], facecolor=COLOURS[model],
                           edgecolor="white", linewidth=0.4, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ticks = [t for t in (0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5) if lo <= t <= hi]
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(COMMA)
            axis.set_minor_formatter(NullFormatter())
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.grid(True, axis="both", which="major")
        ax.set_xlabel("Latence moyenne observée (ms)")
        ax.set_ylabel("Latence moyenne prédite (ms)")
        ax.text(0.97, 0.03, "zone grise : ±10 %", transform=ax.transAxes, ha="right",
                va="bottom", color=TEXT_2, fontsize=6.5)
        model_handles = [Line2D([], [], linestyle="", marker="o", markersize=4.5,
                                markerfacecolor=COLOURS[m], markeredgecolor="white",
                                label=LABELS[m].split(" ")[0]) for m in MODELS]
        card_handles = [Line2D([], [], linestyle="", marker=CARD_MARKERS[c], markersize=4,
                               markerfacecolor=TEXT_2, markeredgecolor="white",
                               label=f"C = {c}") for c in CARDINALITIES]
        leg = ax.legend(handles=model_handles, loc="upper left", title="Modèle",
                        title_fontsize=7, handletextpad=0.2, borderaxespad=0.3)
        ax.add_artist(leg)
        ax.legend(handles=card_handles, loc="upper left", bbox_to_anchor=(0.2, 1.0),
                  title="Cardinalité", title_fontsize=7, handletextpad=0.2, borderaxespad=0.3)
        fig.tight_layout()
        _save(fig, Path(out), preview)


# --------------------------------------------------------------------------- CLI

FIGURES = ("operations", "scenarios", "trajectory_A", "trajectory_B", "trajectory_C",
           "pred_vs_obs")
NEEDS_PREDICTIONS = {"trajectory_A", "trajectory_B", "trajectory_C", "pred_vs_obs"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--predictions", type=Path, default=PREDICTIONS)
    p.add_argument("--observed", type=Path, default=OBSERVED)
    p.add_argument("--unit-costs", type=Path, default=UNIT_COSTS)
    p.add_argument("--figures", nargs="+", choices=FIGURES, default=list(FIGURES))
    p.add_argument("--preview", type=Path, default=None,
                   help="also write a PNG preview of each figure in this folder")
    args = p.parse_args(argv)

    pred = load_predictions(args.predictions) if NEEDS_PREDICTIONS & set(args.figures) else None
    observed = pd.read_csv(args.observed)
    out, preview = args.out, args.preview
    for name in args.figures:
        path = out / f"fig_{name}.pdf"
        if name == "operations":
            fig_operations(pd.read_csv(args.unit_costs), path, preview)
        elif name == "scenarios":
            fig_scenarios(observed, path, preview)
        elif name == "trajectory_A":
            fig_trajectory_A(observed, pred, path, preview)
        elif name == "trajectory_B":
            fig_trajectory_B(observed, pred, path, preview)
        elif name == "trajectory_C":
            fig_trajectory_C(observed, pred, path, preview)
        elif name == "pred_vs_obs":
            fig_pred_vs_obs(pred, path, preview)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
