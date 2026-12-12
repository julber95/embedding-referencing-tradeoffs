# Raw measurements (P2)

Produced by `uv run python -m bench.experiments` (810 runs, 107 min, single session),
from commit `c1ec873` without local changes: see `environment.json` (machine, versions,
WiredTiger cache, write concern `w:1`).

## Files

| Path | Content |
| --- | --- |
| `card<C>/<workload>/<model>_rep<r>.csv.gz` | One row per measured operation (contract 3) |
| `card<C>/<workload>/<model>_rep<r>.json` | Run summary: seed, duration, throughput, start time |
| `runs.csv` | All run summaries, one line per run |
| `environment.json` | Machine and software versions |

CSV columns (contract 3):
`experiment,model,cardinality,workload,write_pct,repetition,operation,latency_ms,n_queries`

- `experiment`: `S` (5 scenarios), `A` (write share 15 → 75 %), `B` (CRM → Consultation).
- `repetition` r uses seed 41 + r (42 to 46); the same seed gives the same sequence for every model.
- 27 workloads × 3 cardinalities (5, 50, 500) × 2 models (embedding, referencing) × 5 repetitions.
  `crm_w15` and `crm_to_consultation_00` replay `crm`, and `crm_to_consultation_10` replays
  `consultation`, with the same seeds.

Reading everything with pandas:

```python
import glob, pandas as pd
df = pd.concat(pd.read_csv(f) for f in glob.glob("results/raw/card*/*/*.csv.gz"))
```

## Measurement noise

Coefficient of variation between the 5 repetitions of a configuration: median 8.8 %
(90th percentile 13.7 %) for the mean latency, 12.4 % (22 %) for P99. The same sequence
replayed in two runs (the duplicates above) differs by 9 to 13 % on average. No drift over
the session (±2 %). Differences between models below ~10 % should be treated as ties.
