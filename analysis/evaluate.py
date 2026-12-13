"""Evaluation of the cost model and of simple rules for choosing a data model.

Cost model: the predicted mean latency of a workload, for a model and a cardinality, is
    predicted_ms = sum_i p_i * t_i
with p_i the frequency of operation i (workloads.yaml) and t_i its calibrated unit cost
(`mean_ms` of results/calibration/unit_costs.csv). An operation with p_i > 0 and no t_i
is an error.

Evaluation sets (observed latencies from results/analysis/observed.csv):
    ER     session1, embedding + referencing, experiments S, A, B, duplicate workloads
           excluded: 24 workloads x 3 cardinalities = 72 configurations (main E/R set)
    C3     session2, experiment C, embedding + referencing + hybrid, all 11 steps
           (duplicate_of ignored): 11 x 3 = 33 configurations (main 3-model set, one session)
    H_SAB  hybrid from session2 (S, A, B, duplicates excluded) against embedding and
           referencing from session1: 72 configurations (secondary, APPROXIMATE). The two
           sessions do not run at the same speed: hybrid's observed latency (mean and std)
           is multiplied by the session-drift factor
               f = mean over the 10 anchor configurations (5 scenarios x E, R at C = 50)
                   of session1 mean_ms / anchors mean_ms.
           f is measured at C = 50 only and applied at every cardinality: this is an
           approximation. Predictions are not corrected.
The script fails if a set does not have its expected number of configurations or if a model
is missing for a configuration.

Recommendation methods, per configuration:
    always_E, always_R (always_H in the sets with hybrid)
    write_rule        from the calibration only: per cardinality and model m, read_avg_m and
                      write_avg_m = simple means of t_i over the 5 reads / the 3 writes;
                      L_m(w) = (1 - w) read_avg_m + w write_avg_m; the model (E or R only)
                      with the lower L_m at the workload's write share w. The crossing point
                      theta of L_E and L_R is written to thresholds.csv.
    cardinality_rule  E if cardinality <= 50, else R (one-to-few / one-to-many guidance)
    cost_model        the set's model with the lowest predicted_ms
    oracle            the best observed model (lowest observed mean_ms)

Metrics (tie margin TIE_MARGIN = 10 %):
    decisive    the second-best observed model is at least 10 % slower than the best
    agreement   share (%) of DECISIVE configurations where recommended == best observed;
                ties are counted separately (n_ties)
    regret      observed(recommended) / observed(best) - 1 (%), on ALL configurations
    prediction errors per set, model and cardinality: MAE (ms), mean absolute relative
                error and mean signed relative error (bias), in %

Tipping intervals: trajectories A, B (session1, E/R, every step including duplicates) and
C (session2, E/R/H). Per cardinality, steps are ordered by x (A: write_pct; B, C: step
t = k / (n - 1)); every change of preferred model between consecutive steps is reported as
an interval [x_before, x_after], for the observed and the predicted preference, with a tie
flag (an endpoint where the two best models are within 10 %).

Outputs (in --out, default results/analysis/):
    predictions.csv         one row per (set, cardinality, workload, model): x, observed and
                            predicted latency, error; `in_metrics` is False for duplicate
                            workloads (kept for complete trajectory curves)
    recommendations.csv     one row per (set, configuration, method); regret in %
    metrics.csv             one row per (set, method): agreement, mean / max regret (in %)
    prediction_errors.csv   per (set, model, cardinality), per (set, model) and per set
    thresholds.csv          theta of the write rule per cardinality
    session_drift.json      f and its 10 ratios
    tipping.csv             tipping intervals
    tab_recommendations.tex, tab_prediction_error.tex   LaTeX tables (booktabs, French)

    uv run python -m analysis.evaluate
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

from bench.workloads import READS, WRITES, load_workloads

ROOT = Path(__file__).resolve().parents[1]
OBSERVED = ROOT / "results" / "analysis" / "observed.csv"
UNIT_COSTS = ROOT / "results" / "calibration" / "unit_costs.csv"

E, R, H = "embedding", "referencing", "hybrid"
LETTER = {E: "E", R: "R", H: "H"}
CARDINALITIES = (5, 50, 500)
TIE_MARGIN = 0.10
CARDINALITY_RULE_MAX = 50            # cardinality_rule: E up to this cardinality, R above
DRIFT_CARDINALITY = 50
N_ANCHORS = 10                       # 5 scenarios x (embedding, referencing) at C = 50
SETS = {
    # name: models, expected number of configurations (cardinality, workload) in the metrics
    "ER": ((E, R), 72),
    "C3": ((E, R, H), 33),
    "H_SAB": ((E, R, H), 72),
}
MAIN_SETS = ("ER", "C3")
PREDICTION_COLUMNS = ["set", "source", "experiment", "cardinality", "workload", "model", "x",
                      "observed_ms", "observed_std_ms", "predicted_ms", "error_ms", "rel_error",
                      "in_metrics"]
EXPERIMENT_ORDER = ["S", "A", "B", "C"]


# ---------------------------------------------------------------- cost model
def unit_cost_table(unit_costs: pd.DataFrame) -> dict:
    """(cardinality, model) -> {operation: t_i}; fails on a repeated (cardinality, model, operation)."""
    keys = ["cardinality", "model", "operation"]
    if unit_costs.duplicated(keys).any():
        raise ValueError(f"repeated unit costs:\n{unit_costs[unit_costs.duplicated(keys, keep=False)]}")
    if unit_costs["mean_ms"].isna().any():
        raise ValueError("unit_costs.csv has an empty mean_ms")
    table = {}
    for (c, m), g in unit_costs.groupby(["cardinality", "model"]):
        table[(int(c), m)] = dict(zip(g["operation"], g["mean_ms"].astype(float)))
    return table


def predict(operations: dict, costs: dict) -> float:
    """sum_i p_i * t_i; an operation with p_i > 0 must have a unit cost."""
    missing = sorted(op for op, p in operations.items() if p > 0 and op not in costs)
    if missing:
        raise KeyError(f"no unit cost for {missing}")
    return sum(p * costs[op] for op, p in operations.items() if p > 0)


def costs_of(table: dict, cardinality: int, model: str) -> dict:
    if (cardinality, model) not in table:
        raise KeyError(f"no unit costs for cardinality {cardinality}, model {model}")
    return table[(cardinality, model)]


# ---------------------------------------------------------------- x of a workload
def step_positions(workloads: dict) -> dict[str, float]:
    """Workload -> x: write_pct for S and A, step t = k / (n - 1) for B and C.

    k is the position of the workload in its trajectory (bench.workloads expands the steps in
    order); the `_kk` suffix of the name must agree with it."""
    x = {}
    for exp in EXPERIMENT_ORDER:
        names = [n for n, w in workloads.items() if w.experiment == exp]
        if not names:
            raise ValueError(f"no workload for experiment {exp}")
        if exp in ("S", "A"):
            x.update({n: float(workloads[n].write_pct) for n in names})
            continue
        if len(names) < 2:
            raise ValueError(f"trajectory {exp} has fewer than 2 steps")
        for k, n in enumerate(names):
            suffix = n.rsplit("_", 1)[-1]
            if not suffix.isdigit() or int(suffix) != k:
                raise ValueError(f"workload {n!r}: suffix does not match its step {k} in trajectory {exp}")
            x[n] = k / (len(names) - 1)
    return x


# ---------------------------------------------------------------- session drift
def drift_factor(observed: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """f = mean of session1 / anchors mean_ms over the 5 scenarios x (E, R) at C = 50."""
    keys = ["cardinality", "workload", "model"]
    sel = (observed["experiment"] == "S") & (observed["cardinality"] == DRIFT_CARDINALITY) \
        & observed["model"].isin([E, R])
    anchors = observed[sel & (observed["source"] == "anchors")][keys + ["mean_ms"]]
    s1 = observed[sel & (observed["source"] == "session1")][keys + ["mean_ms"]]
    pairs = anchors.merge(s1, on=keys, how="outer", suffixes=("_anchors", "_session1"),
                          validate="one_to_one")
    if pairs.isna().any().any():
        raise ValueError(f"anchor configurations without a session1 counterpart (or vice versa):\n{pairs}")
    if len(pairs) != N_ANCHORS:
        raise ValueError(f"{len(pairs)} anchor pairs, expected {N_ANCHORS}")
    pairs["ratio"] = pairs["mean_ms_session1"] / pairs["mean_ms_anchors"]
    return float(pairs["ratio"].mean()), pairs.reset_index(drop=True)


# ---------------------------------------------------------------- evaluation sets
def _rows(observed, source, experiments, models):
    d = observed[(observed["source"] == source) & observed["experiment"].isin(experiments)
                 & observed["model"].isin(models)].copy()
    if d.empty:
        raise ValueError(f"no observed row for source {source}, experiments {experiments}, models {models}")
    return d


def build_set(observed: pd.DataFrame, name: str, f: float | None = None) -> pd.DataFrame:
    """Observed rows of one evaluation set, with `in_metrics` and `observed_ms`/`observed_std_ms`."""
    if name == "ER":
        d = _rows(observed, "session1", ["S", "A", "B"], [E, R])
        d["in_metrics"] = d["duplicate_of"] == ""
        d["factor"] = 1.0
    elif name == "C3":
        d = _rows(observed, "session2", ["C"], [E, R, H])
        d["in_metrics"] = True
        d["factor"] = 1.0
    elif name == "H_SAB":
        if f is None:
            raise ValueError("H_SAB needs the session-drift factor f")
        er = _rows(observed, "session1", ["S", "A", "B"], [E, R])
        h = _rows(observed, "session2", ["S", "A", "B"], [H])
        er["factor"], h["factor"] = 1.0, f
        d = pd.concat([er, h], ignore_index=True)
        d["in_metrics"] = d["duplicate_of"] == ""
    else:
        raise ValueError(f"unknown set {name!r}")
    d.insert(0, "set", name)
    d["observed_ms"] = d["mean_ms"] * d["factor"]
    d["observed_std_ms"] = d["std_ms"] * d["factor"]
    check_set(d, name)
    return d.drop(columns=["factor"])


def check_set(d: pd.DataFrame, name: str) -> None:
    models, expected = SETS[name]
    keys = ["cardinality", "workload"]
    if d.duplicated(keys + ["model"]).any():
        raise ValueError(f"set {name}: repeated (cardinality, workload, model)")
    per_config = d.groupby(keys).agg(models=("model", lambda s: tuple(sorted(s))),
                                     in_metrics=("in_metrics", "unique"))
    bad = per_config[per_config["models"] != tuple(sorted(models))]
    if len(bad):
        raise ValueError(f"set {name}: configurations without exactly the models {models}:\n{bad}")
    mixed = per_config[per_config["in_metrics"].map(len) != 1]
    if len(mixed):
        raise ValueError(f"set {name}: a duplicate workload for some models only:\n{mixed}")
    n = int(per_config["in_metrics"].map(lambda v: bool(v[0])).sum())
    if n != expected:
        raise ValueError(f"set {name}: {n} configurations in the metrics, expected {expected}")
    if sorted(d["cardinality"].unique()) != list(CARDINALITIES):
        raise ValueError(f"set {name}: cardinalities {sorted(d['cardinality'].unique())}")


def add_predictions(d: pd.DataFrame, workloads: dict, table: dict, x: dict) -> pd.DataFrame:
    d = d.copy()
    d["x"] = d["workload"].map(x)
    if d["x"].isna().any():
        raise ValueError(f"workloads without x: {sorted(d[d['x'].isna()]['workload'].unique())}")
    d["predicted_ms"] = [predict(workloads[w].operations, costs_of(table, int(c), m))
                         for w, c, m in zip(d["workload"], d["cardinality"], d["model"])]
    d["error_ms"] = d["predicted_ms"] - d["observed_ms"]
    d["rel_error"] = d["error_ms"] / d["observed_ms"]
    order = {n: i for i, n in enumerate(workloads)}
    d["_s"] = d["set"].map(list(SETS).index)
    d["_e"] = d["experiment"].map(EXPERIMENT_ORDER.index)
    d["_w"] = d["workload"].map(order)
    d = d.sort_values(["_s", "cardinality", "_e", "_w", "model"]).drop(columns=["_s", "_e", "_w"])
    return d.reset_index(drop=True)


# ---------------------------------------------------------------- decisions
def argmin(values: dict) -> str:
    """Key of the smallest value; an exact tie is an error (no arbitrary choice)."""
    best = min(values, key=values.get)
    if sum(v == values[best] for v in values.values()) > 1:
        raise ValueError(f"exact tie between models: {values}")
    return best


def classify(observed: dict, margin: float = TIE_MARGIN) -> tuple[str, bool]:
    """(best model, decisive): decisive if the second best is >= margin slower than the best."""
    if len(observed) < 2:
        raise ValueError(f"at least 2 models are needed, got {observed}")
    best = argmin(observed)
    second = min(v for m, v in observed.items() if m != best)
    return best, second / observed[best] - 1 >= margin - 1e-12


def read_write_lines(costs: dict) -> tuple[float, float]:
    """(read_avg, write_avg): simple means of t_i over the reads and over the writes."""
    for op in READS + WRITES:
        if op not in costs:
            raise KeyError(f"no unit cost for {op}")
    return (sum(costs[op] for op in READS) / len(READS), sum(costs[op] for op in WRITES) / len(WRITES))


def line(read_avg: float, write_avg: float, w: float) -> float:
    return (1 - w) * read_avg + w * write_avg


def threshold(lines: dict) -> dict:
    """Crossing point theta in [0, 1] of the E and R lines {model: (read_avg, write_avg)}."""
    (re_, we_), (rr, wr) = lines[E], lines[R]
    slope = (we_ - re_) - (wr - rr)          # d/dw of L_E - L_R
    theta = (rr - re_) / slope if slope != 0 else math.nan
    crossing = not math.isnan(theta) and 0 <= theta <= 1
    below = argmin({m: line(*lines[m], 0.0) for m in (E, R)})
    above = argmin({m: line(*lines[m], 1.0) for m in (E, R)})
    if not crossing:
        theta = math.nan
        if below != above:
            raise ValueError(f"lines cross in [0, 1] but theta was not found: {lines}")
    return {"theta": theta, "crossing": crossing, "model_below": below, "model_above": above}


def thresholds(table: dict) -> pd.DataFrame:
    rows = []
    for c in CARDINALITIES:
        lines = {m: read_write_lines(costs_of(table, c, m)) for m in (E, R)}
        rows.append({"cardinality": c, "read_avg_E": lines[E][0], "write_avg_E": lines[E][1],
                     "read_avg_R": lines[R][0], "write_avg_R": lines[R][1], **threshold(lines)})
    t = pd.DataFrame(rows)
    t["theta_write_pct"] = 100 * t["theta"]
    return t


def write_rule(table: dict, cardinality: int, write_pct: float) -> str:
    w = write_pct / 100
    return argmin({m: line(*read_write_lines(costs_of(table, cardinality, m)), w) for m in (E, R)})


def cardinality_rule(cardinality: int) -> str:
    return E if cardinality <= CARDINALITY_RULE_MAX else R


def methods_of(models: tuple) -> list[str]:
    return [f"always_{LETTER[m]}" for m in models] + ["write_rule", "cardinality_rule", "cost_model", "oracle"]


def recommendations(preds: pd.DataFrame, table: dict) -> pd.DataFrame:
    rows = []
    for (s, c, w), g in preds[preds["in_metrics"]].groupby(["set", "cardinality", "workload"], sort=False):
        models = SETS[s][0]
        obs = dict(zip(g["model"], g["observed_ms"]))
        pred = dict(zip(g["model"], g["predicted_ms"]))
        write_pct = g["write_pct"].iloc[0]
        best, decisive = classify(obs)
        rec = {f"always_{LETTER[m]}": m for m in models}
        rec |= {"write_rule": write_rule(table, int(c), write_pct), "cardinality_rule": cardinality_rule(int(c)),
                "cost_model": argmin(pred), "oracle": best}
        for method in methods_of(models):
            r = rec[method]
            rows.append({"set": s, "cardinality": c, "workload": w, "method": method, "recommended": r,
                         "best": best, "decisive": decisive, "regret": 100 * (obs[r] / obs[best] - 1)})
    return pd.DataFrame(rows)


def metrics(recs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (s, method), g in recs.groupby(["set", "method"], sort=False):
        dec = g[g["decisive"]]
        rows.append({"set": s, "method": method, "n_configs": len(g), "n_decisive": len(dec),
                     "n_ties": int((~g["decisive"]).sum()),
                     "agreement": 100 * (dec["recommended"] == dec["best"]).mean() if len(dec) else math.nan,
                     "mean_regret": g["regret"].mean(), "max_regret": g["regret"].max()})
    return pd.DataFrame(rows)


def prediction_errors(preds: pd.DataFrame) -> pd.DataFrame:
    d = preds[preds["in_metrics"]].copy()
    d["abs_error"] = d["error_ms"].abs()
    d["abs_rel"] = d["rel_error"].abs()
    out = []
    for keys, fill in ((["set", "model", "cardinality"], {}), (["set", "model"], {"cardinality": "all"}),
                       (["set"], {"model": "all", "cardinality": "all"})):
        g = d.groupby(keys, sort=False).agg(n=("error_ms", "size"), mae_ms=("abs_error", "mean"),
                                            mean_abs_rel_error_pct=("abs_rel", "mean"),
                                            mean_rel_error_pct=("rel_error", "mean")).reset_index()
        for k, v in fill.items():
            g[k] = v
        out.append(g)
    e = pd.concat(out, ignore_index=True)
    e[["mean_abs_rel_error_pct", "mean_rel_error_pct"]] *= 100
    return e[["set", "model", "cardinality", "n", "mae_ms", "mean_abs_rel_error_pct", "mean_rel_error_pct"]]


# ---------------------------------------------------------------- tipping intervals
def preference(values: dict) -> tuple[str, bool]:
    best, decisive = classify(values)
    return best, not decisive


def tipping_intervals(steps: pd.DataFrame) -> list[dict]:
    """steps: one row per step, columns x, preferred, tie (any order). One dict per change of
    preferred model between consecutive steps, or a single 'no change' dict."""
    s = steps.sort_values("x").reset_index(drop=True)
    if s["x"].duplicated().any():
        raise ValueError(f"repeated x in a trajectory: {s['x'].tolist()}")
    out = []
    for a, b in zip(s.iloc[:-1].itertuples(), s.iloc[1:].itertuples()):
        if a.preferred != b.preferred:
            out.append({"change": True, "x_before": a.x, "x_after": b.x, "from_model": a.preferred,
                        "to_model": b.preferred, "tie_flag": bool(a.tie or b.tie)})
    if not out:
        p = s["preferred"].iloc[0]
        out.append({"change": False, "x_before": math.nan, "x_after": math.nan, "from_model": p,
                    "to_model": p, "tie_flag": bool(s["tie"].any())})
    return out


def tipping(preds: pd.DataFrame) -> pd.DataFrame:
    """Trajectories A, B from set ER (every step, duplicates included) and C from set C3."""
    rows = []
    for traj, s in (("A", "ER"), ("B", "ER"), ("C", "C3")):
        d = preds[(preds["set"] == s) & (preds["experiment"] == traj)]
        if d.empty:
            raise ValueError(f"no row for trajectory {traj}")
        for c, g in d.groupby("cardinality"):
            for kind, col in (("observed", "observed_ms"), ("predicted", "predicted_ms")):
                steps = []
                for x, gs in g.groupby("x"):
                    preferred, tie = preference(dict(zip(gs["model"], gs[col])))
                    steps.append({"x": x, "preferred": preferred, "tie": tie})
                for r in tipping_intervals(pd.DataFrame(steps)):
                    rows.append({"trajectory": traj, "cardinality": c, "kind": kind, **r})
    cols = ["trajectory", "cardinality", "kind", "change", "x_before", "x_after", "from_model",
            "to_model", "tie_flag"]
    return pd.DataFrame(rows)[cols]


# ---------------------------------------------------------------- LaTeX
def fr(value: float, digits: int = 1) -> str:
    """French decimal comma, math minus sign; NaN -> em dash."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "---"
    text = f"{value:.{digits}f}".replace(".", ",")
    return "$-$" + text[1:] if text.startswith("-") else text


METHOD_LABELS = [("always_E", "Toujours E"), ("always_R", "Toujours R"), ("always_H", "Toujours H"),
                 ("write_rule", "Règle lectures/écritures"), ("cardinality_rule", "Règle cardinalité"),
                 ("cost_model", "Modèle de coût"), ("oracle", "Meilleur modèle observé")]


def tab_recommendations(m: pd.DataFrame) -> str:
    idx = m.set_index(["set", "method"])
    n = {s: {k: int(idx.loc[(s, "oracle"), k]) for k in ("n_configs", "n_decisive")} for s in MAIN_SETS}
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Recommandation du modèle de données : accord avec le meilleur modèle observé "
        r"(configurations décisives, écart d'au moins 10\,\% entre les deux meilleurs modèles) "
        r"et regret moyen (surcoût de latence du modèle recommandé par rapport au meilleur, sur "
        rf"toutes les configurations). E/R : session 1, {n['ER']['n_configs']} configurations dont "
        rf"{n['ER']['n_decisive']} décisives ; E/R/H : trajectoire C, session 2, {n['C3']['n_configs']} "
        rf"configurations dont {n['C3']['n_decisive']} décisives.}}",
        r"\label{tab:recommendations}", r"\small",
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r" & \multicolumn{2}{c}{E/R (S, A, B)} & \multicolumn{2}{c}{E/R/H (C)} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r"Méthode & Accord (\%) & Regret (\%) & Accord (\%) & Regret (\%) \\", r"\midrule",
    ]
    for method, label in METHOD_LABELS:
        if method == "oracle":
            lines.append(r"\midrule")
        cells = []
        for s in MAIN_SETS:
            if (s, method) in idx.index:
                r = idx.loc[(s, method)]
                cells += [fr(r.agreement), fr(r.mean_regret)]
            else:
                cells += ["---", "---"]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def tab_prediction_error(e: pd.DataFrame) -> str:
    idx = e.set_index(["set", "model", "cardinality"])
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Erreur de prédiction du modèle de coût $\sum_i p_i t_i$ : erreur absolue "
        r"moyenne (EAM, ms), erreur relative absolue moyenne et biais (erreur relative signée "
        r"moyenne, positive si la latence est surestimée), par modèle et cardinalité.}",
        r"\label{tab:prediction_error}", r"\small",
        r"\begin{tabular}{llrrrrrr}", r"\toprule",
        r" & & \multicolumn{3}{c}{E/R (S, A, B)} & \multicolumn{3}{c}{E/R/H (C)} \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8}",
        r"Modèle & $C$ & EAM (ms) & Err. rel. (\%) & Biais (\%) & EAM (ms) & Err. rel. (\%) & Biais (\%) \\",
        r"\midrule",
    ]

    def cells(s, m, c):
        if (s, m, c) not in idx.index:
            return ["---"] * 3
        r = idx.loc[(s, m, c)]
        return [fr(r.mae_ms, 3), fr(r.mean_abs_rel_error_pct), fr(r.mean_rel_error_pct)]

    for m in (E, R, H):
        for c in (*CARDINALITIES, "all"):
            label = "toutes" if c == "all" else str(c)
            lines.append(f"{LETTER[m] if c == CARDINALITIES[0] else ''} & {label} & "
                         + " & ".join(cells("ER", m, c) + cells("C3", m, c)) + r" \\")
        lines.append(r"\midrule")
    lines.append(r"Tous & toutes & " + " & ".join(cells("ER", "all", "all") + cells("C3", "all", "all")) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main
def evaluate(observed: pd.DataFrame, unit_costs: pd.DataFrame, workloads: dict) -> dict:
    table = unit_cost_table(unit_costs)
    x = step_positions(workloads)
    f, ratios = drift_factor(observed)
    sets = pd.concat([build_set(observed, s, f) for s in SETS], ignore_index=True)
    preds = add_predictions(sets, workloads, table, x)
    recs = recommendations(preds, table)
    return {"predictions": preds, "recommendations": recs, "metrics": metrics(recs),
            "prediction_errors": prediction_errors(preds), "thresholds": thresholds(table),
            "f": f, "ratios": ratios, "tipping": tipping(preds)}


def summary(res: dict) -> str:
    out = [f"session drift f = {res['f']:.4f} (applied to hybrid in H_SAB only, measured at C = 50)", ""]
    m = res["metrics"].copy()
    out.append(m.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    out.append("")
    t = res["thresholds"][["cardinality", "theta_write_pct", "model_below", "model_above"]]
    out.append("write rule threshold (write %):\n" + t.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    out.append("")
    tp = res["tipping"]
    out.append("tipping intervals:\n" + tp.to_string(index=False, float_format=lambda v: f"{v:g}"))
    out.append("")
    e = res["prediction_errors"]
    out.append("prediction errors:\n" + e.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--observed", type=Path, default=OBSERVED)
    parser.add_argument("--unit-costs", type=Path, default=UNIT_COSTS)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "analysis")
    args = parser.parse_args()
    observed = pd.read_csv(args.observed, keep_default_na=False)   # duplicate_of: "" = not a duplicate
    res = evaluate(observed, pd.read_csv(args.unit_costs), load_workloads())

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    res["predictions"][PREDICTION_COLUMNS].to_csv(out / "predictions.csv", index=False, float_format="%.6g")
    res["recommendations"].to_csv(out / "recommendations.csv", index=False, float_format="%.6g")
    res["metrics"].to_csv(out / "metrics.csv", index=False, float_format="%.6g")
    res["prediction_errors"].to_csv(out / "prediction_errors.csv", index=False, float_format="%.6g")
    res["thresholds"].to_csv(out / "thresholds.csv", index=False, float_format="%.6g")
    res["tipping"].to_csv(out / "tipping.csv", index=False, float_format="%.6g")
    (out / "session_drift.json").write_text(json.dumps({
        "f": res["f"],
        "definition": "mean over the anchor configurations (5 scenarios x embedding, referencing, "
                      "C = 50) of session1 mean_ms / anchors mean_ms",
        "use": "multiplies hybrid's observed mean_ms and std_ms (session2) in set H_SAB, at every "
               "cardinality: an approximation, the factor is measured at C = 50 only",
        "ratios": res["ratios"].to_dict(orient="records"),
    }, indent=2) + "\n")
    (out / "tab_recommendations.tex").write_text(tab_recommendations(res["metrics"]))
    (out / "tab_prediction_error.tex").write_text(tab_prediction_error(res["prediction_errors"]))
    print(summary(res))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
