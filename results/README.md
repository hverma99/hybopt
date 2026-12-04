# Benchmark results

Runtime results of the embedding methods, organized by benchmark, activation function and method.
A benchmark is the function (or data set) the networks were trained on.

```
results/
└── <benchmark>/                 peaks, ackley, himmelblau
    └── <activation>/            relu (tanh to come)
        ├── protocol.json        settings, config, Gurobi and Python version, machine, git commit
        └── <method>.csv         one row per network and Gurobi seed
```

A method's CSV is named after its registry key without the activation prefix: `relu/bigm_ia.csv`
holds `relu.bigm_ia`. All CSVs have the same columns (below), so they can be read together:

```python
import pandas as pd
from pathlib import Path

results = pd.concat(pd.read_csv(path) for path in Path("results").glob("*/*/*.csv"))
```

`scripts/benchmark.py` writes this layout; rerunning it adds only the runs that are missing
(`python scripts/benchmark.py configs/benchmark_relu.yaml`). The Gurobi progress logs (`*.log`) are
not committed.

## ReLU runtime study (issue #14)

| Method | Key | CSV | Run | Optimal / time limit | Total time |
|---|---|---|---|---|---|
| R1 | `relu.bigm_ia` | `bigm_ia.csv` | 2026-11-28, 13:01–21:38 | 55 / 5 | 5.39 h |
| R2 | `relu.bigm_obbt` | `bigm_obbt.csv` | 2026-11-28 22:01 to 2026-11-29 02:23 | 57 / 3 | 4.35 h |
| R3 | `relu.bigm_scaled` | `bigm_scaled.csv` | 2026-11-29, 02:23–08:06 | 55 / 5 | 5.72 h |
| R5 | `relu.bigm_scaled_obbt` | `bigm_scaled_obbt.csv` | 2026-11-29, 12:38–17:18 | 57 / 3 | 4.67 h |

- **Networks:** every saved ReLU network in `outputs/relu/models/`: 20 per benchmark (1–4 hidden
  layers × 10–50 neurons), 60 in all, so each ReLU CSV has 20 rows.
- **Settings:** Gurobi 13.0.3, 3000 s time limit, 6 threads, Gurobi seed 0, all other parameters at
  their defaults, on an Apple M4 laptop (10 cores). The methods ran one after another (times in US
  Eastern); total time is `solve_seconds` + `build_seconds` over all 60 networks.
- **Time limits:** every method hit the time limit on Ackley h3x40, h4x40 and h4x50; R1 and R3 also
  on Ackley h3x50 and h4x30. Where methods are optimal, their objectives agree to within 2e-5
  (absolute), and every `objective` is within 1e-4 of `network_value_at_x`: the big-M encodings are
  exact up to Gurobi's integrality tolerance.
- **Code:** the runs were made on local commits before the branch was rebased onto `main`;
  `protocol.json` names one of them, which is not on GitHub. That code differs from `main` only in
  formatting, in the default LP solver of `obbt_bounds` (now the first available of Gurobi and
  HiGHS: Gurobi here, as in the runs), and in where the results are written (one JSON file per run
  then; the rows were moved here unchanged). Rerunning repeats the study.
- **Power:** on battery for R1 on `peaks__relu__h4x50__t0`, for R2 up to and including the h4x20
  networks and the first 1.5 minutes of `ackley__relu__h3x30__t0`, and for R5 up to and including
  the h2x50 networks and the first 7 minutes of `ackley__relu__h3x40__t0` (Low Power Mode off); on
  AC power otherwise.
- **Variability:** each solve ran once with one seed, and times of hard instances vary between
  seeds, so small differences between methods are not significant.

## Columns

| Column | Meaning |
|---|---|
| `network` | Folder name in `outputs/<activation>/models/`: `<benchmark>__<activation>__h<depth>x<width>__t<train seed>` |
| `function`, `activation`, `depth`, `width`, `train_seed` | Parsed from `network`; `function` is the benchmark, `depth` the number of hidden layers, `width` the neurons per hidden layer |
| `method` | Registry key |
| `gurobi_seed` | Gurobi's `Seed` parameter |
| `status` | `optimal` or `time_limit` (no other status occurred) |
| `objective` | Best output value found (the incumbent) |
| `best_bound` | Gurobi's lower bound on the minimum when it stopped |
| `gap` | Gurobi's relative MIP gap (≤ 1e-4 when `optimal`) |
| `solve_seconds` | Gurobi's runtime |
| `build_seconds` | Building the Pyomo model with `embed`, including OBBT (R2, R5) and scaling (R3, R5) |
| `nodes` | Branch-and-bound nodes |
| `lp_relaxation_bound` | Minimum of the model with every binary relaxed to [0, 1], solved separately |
| `n_variables`, `n_constraints`, `n_binaries` | Size of the model passed to Gurobi (before presolve) |
| `n_hidden_neurons` | depth × width |
| `n_stably_active`, `n_stably_inactive` | Hidden neurons with lower bound ≥ 0 / upper bound ≤ 0 under the method's bounds (they need no binary) |
| `mean_big_m` | Mean of max(−L, U) over the remaining (unstable) hidden neurons; for R3 and R5 in the units of the scaled network |
| `x` | The input at `objective`, as a JSON list (empty if no solution was found) |
| `network_value_at_x` | The network evaluated at `x` (NumPy forward pass); equals `objective` up to Gurobi's tolerances |
| `finished_at` | When the solve finished (UTC) |
