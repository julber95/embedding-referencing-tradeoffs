# Calibration of unit costs (P3)

Second measurement session (13 December 2026, same machine as `results/raw/`), from commit
`7081294`: see `raw/environment.json`.

## Files

| Path | Content |
| --- | --- |
| `raw/card<C>/<operation>/<model>_rep<r>.csv.gz` | One row per measured operation (contract 3, `experiment` = `CAL`) |
| `raw/card<C>/<operation>/<model>_rep<r>.json` | Run summary |
| `raw/runs.csv`, `raw/environment.json` | All run summaries; machine and versions |
| `unit_costs.csv` | Unit cost tᵢ per (cardinality, model, operation): mean, median, P95, P99, std of the repetition means, mean number of queries |
| `anchors/` | Anchor runs (same layout as `results/raw/`) |

Produced by `uv run python -m analysis.calibrate`: each of the 8 operations (R1–R5, W1–W3) run
alone, 1 000 operations × 5 repetitions (seeds 42–46), for embedding, referencing and hybrid
at C = 5, 50, 500 (360 runs). Same 500-read warm-up for every run, database restored before
every run.

Noise: coefficient of variation between repetitions, median 17.7 % (90th percentile 30.8 %)
for the mean latency, 31 % for P99. Higher than the 10 000-operation runs because runs are
10 times shorter.

## Anchor runs

`anchors/`: the 5 scenarios at C = 50, embedding and referencing, 5 repetitions (50 runs),
identical to the corresponding runs of `results/raw/`, replayed in this session to measure the
drift between sessions. Mean latency is about 6 % lower than in `results/raw/` (ratio 0.86 to
1.03 per configuration); the embedding/referencing ranking is the same for all 5 scenarios.
