# Second measurement session (P2/P3)

Same machine, protocol and file layout as `results/raw/` (see its README), from commit
`7081294`: see `environment.json`. `session2.log` is the console output of the whole session
(calibration, anchors, these runs, query statistics).

| Experiment | Workloads | Models | Runs |
| --- | --- | --- | --- |
| `C` (R4 → R5, from CRM, 11 steps) | `crm_r4_to_r5_00` … `_10` | embedding, referencing, hybrid | 495 |
| `S`, `A`, `B` | the 27 workloads of `results/raw/` | hybrid | 405 |

10 000 operations per run, 5 repetitions (seeds 42–46), C = 5, 50, 500.

Noise: coefficient of variation between repetitions, median 9.5 % (90th percentile 16.1 %)
for the mean latency, 13.7 % (23.6 %) for P99.

Comparing with `results/raw/`: this session is about 6 % faster on the anchor runs
(`results/calibration/anchors/`). Compare hybrid with embedding/referencing within trajectory
C, or correct for the drift, before comparing it with `results/raw/` numerically.

## Query statistics

`results/query_stats.csv`, from `uv run python -m bench.query_stats` (MongoDB profiler,
200 operations per (cardinality, model, operation), seed 42): commands, getMores, documents
and keys examined, documents returned and response bytes per operation, plus the plan
summaries. Response bytes are empty for writes. The profiler sees documents, not array
elements: an embedded update counts 1 document examined whatever the array size.
