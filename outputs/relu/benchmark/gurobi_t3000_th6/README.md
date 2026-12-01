# ReLU runtime study (issue #14)

Every saved ReLU network in `outputs/relu/models/` (Peaks, Ackley, Himmelblau × 1–4 hidden layers ×
10–50 neurons: 60 networks), minimized over its input box once per method: 4 methods, 240 solves.
Gurobi 13.0.3, 3000 s time limit, 6 threads, Gurobi seed 0, all other parameters at their defaults,
on an Apple M4 laptop (10 cores).

## Files

```
gurobi_t3000_th6/            <solver>_t<time limit>_th<threads>
├── README.md                this file
├── protocol.json            settings, config, Gurobi and Python version, machine, git commit
├── results.csv              all 240 rows, sorted by depth, width, function, method
└── runs/                    one JSON object per solve, written as soon as the solve finished
    └── <network>__<method>__s<Gurobi seed>.json
```

`results.csv` is rebuilt from `runs/` after every solve, so the two always hold the same rows.
The Gurobi progress log (`run.log`) is not committed.

Load the results with `pandas.read_csv("results.csv")`; `x` is a JSON list
(`json.loads(row["x"])`).

## Columns

| Column | Meaning |
|---|---|
| `network` | Folder name in `outputs/relu/models/`: `<function>__relu__h<depth>x<width>__t<train seed>` |
| `function`, `activation`, `depth`, `width`, `train_seed` | Parsed from `network`; `depth` is the number of hidden layers, `width` the neurons per hidden layer |
| `method` | Registry key (table below) |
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
| `x` | The input at `objective` |
| `network_value_at_x` | The network evaluated at `x` (NumPy forward pass); equals `objective` up to Gurobi's tolerances |
| `finished_at` | When the solve finished (UTC) |

## Methods and runs

The methods ran one after another (times in US Eastern):

| Method | Key | Run | Optimal / time limit | Total time |
|---|---|---|---|---|
| R1 | `relu.bigm_ia` | 2026-11-28, 13:01–21:38 | 55 / 5 | 5.39 h |
| R2 | `relu.bigm_obbt` | 2026-11-28 22:01 to 2026-11-29 02:23 | 57 / 3 | 4.35 h |
| R3 | `relu.bigm_scaled` | 2026-11-29, 02:23–08:06 | 55 / 5 | 5.72 h |
| R5 | `relu.bigm_scaled_obbt` | 2026-11-29, 12:38–17:18 | 57 / 3 | 4.67 h |

Total time is `solve_seconds` + `build_seconds`. Every method hit the time limit on Ackley h3x40,
h4x40 and h4x50; R1 and R3 also on Ackley h3x50 and h4x30. Where methods are optimal, their
objectives agree to within 2e-5 (absolute), and every `objective` is within 1e-4 of
`network_value_at_x`: the big-M encodings are exact up to Gurobi's integrality tolerance.

Rerun (finished runs are skipped, so only missing or new methods are solved):

```
python scripts/benchmark.py configs/benchmark_relu.yaml --output outputs/relu/benchmark/gurobi_t3000_th6
```

## Provenance and conditions

- **Code:** the runs were made on local commits before the branch was rebased onto `main`;
  `protocol.json` names one of them, which is not on GitHub. That code differs from the
  `scripts/benchmark.py` and methods committed with this folder only in formatting and in the default
  LP solver of `obbt_bounds`, which is now the first available of Gurobi and HiGHS: Gurobi here, as
  in the runs. Rerunning repeats the study.
- **Power:** on battery for R1 on `peaks__relu__h4x50__t0`, for R2 up to and including the h4x20
  networks and the first 1.5 minutes of `ackley__relu__h3x30__t0`, and for R5 up to and including
  the h2x50 networks and the first 7 minutes of `ackley__relu__h3x40__t0` (Low Power Mode off); on
  AC power otherwise.
- **Variability:** each solve ran once with one seed, and times of hard instances vary between
  seeds, so small differences between methods are not significant.
