# Benchmark results

Runtime results of the embedding methods, organized by benchmark, activation function and method.
A benchmark is the function (or data set) the networks were trained on.

```
results/
├── <benchmark>/                 peaks, ackley, himmelblau
│   └── <activation>/            relu, tanh
│       ├── protocol.json        settings, config, Gurobi and Python version, machine, git commit
│       ├── <method>.csv         one row per network and Gurobi seed
│       ├── pwl_*.csv            tanh only: the piecewise-linear study (below)
│       ├── pwl_protocol.json    its settings
│       └── pwl_runs/            its per-solve records and accuracy check
└── extended/                    longer time limits for the runs that hit 3000 s (below)
    └── <benchmark>/<activation>/
```

A method's CSV is named after its registry key without the activation prefix: `relu/bigm_ia.csv`
holds `relu.bigm_ia`. The runtime study CSVs have the same columns (below), so they can be read together:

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

## tanh runtime study (`tanh.pq`)

| Method | Key | CSV | Run | Optimal / time limit | Total time |
|---|---|---|---|---|---|
| piecewise-quadratic relaxation | `tanh.pq` | `pq.csv` | 2026-12-05, 12:23–16:08 | 32 / 28 | 25.80 h |

- **Networks:** every saved tanh network in `outputs/tanh/models/`: 20 per benchmark (1–4 hidden
  layers × 10–50 neurons), 60 in all, so each `pq.csv` has 20 rows.
- **Settings:** the protocol of the ReLU study (`configs/benchmark_tanh.yaml`): Gurobi 13.0.3, 3000 s
  time limit, 6 threads, Gurobi seed 0, all other parameters at their defaults; `tanh.pq` with its
  defaults (`tol=0.02`, `max_pieces=12`; `max_pieces` stopped the bisection before `tol` on every
  network, with the widest band about 0.023). Run on Princeton's Adroit cluster with
  `scripts/slurm/benchmark_tanh.sbatch`: one Slurm array task per network, each with 6 cores of an
  Intel Xeon Gold 6226R (2.9 GHz) node (`--constraint=skylake`), Python 3.12.15. The tasks ran
  side by side (times in US Eastern) and were merged into one CSV per benchmark; total time is
  `solve_seconds` + `build_seconds` over all 60 networks. `protocol.json` names the machine only as
  `x86_64`, because `scripts/benchmark.py` reads the processor name on macOS only. The hardware
  differs from the ReLU study (Apple M4), so compare times across the two activations with care.
- **Time limits:** every network with 3 or 4 hidden layers except h3x10 hit the time limit, on
  every benchmark, and so did Himmelblau h2x50. 18 of the 28 found no solution at all (empty
  `objective` and `x`), and their `best_bound` is far below the networks' minima.
- **A relaxation, not an exact method:** `tanh.pq` encloses tanh in convex quadratic bands, so
  `objective` is the minimum of the relaxation and `best_bound` is a valid lower bound on the
  network's minimum, while `network_value_at_x` is the network at the relaxation's minimizer (an
  upper bound on the minimum). Unlike for the ReLU methods, `objective` and `network_value_at_x`
  differ. For the optimal runs, `network_value_at_x` − `objective` is 0.02–0.50 on Ackley,
  0.12–0.45 on Peaks and 12–25 on Himmelblau, whose outputs range over hundreds, so the band width
  of 0.02 in tanh is multiplied by large output weights.
- **Columns:** `lp_relaxation_bound` is the minimum with the binaries relaxed (a convex QCP here,
  not an LP); `n_stably_active`, `n_stably_inactive` and `mean_big_m` are empty, since they are
  defined for the ReLU big-M encodings only.
- **Variability:** each solve ran once with one seed, as in the ReLU study.

## Extended tanh study (`tanh.pq`, 10 h)

The 28 tanh networks that hit the 3000 s limit, solved again with a 36000 s (10 h) limit, in
`extended/<benchmark>/tanh/pq.csv` (same columns). The glob above reads only the 3000 s results,
which stay the ones to compare with the ReLU study; add `extended/` explicitly to use these.

| Method | Key | CSV | Run | Optimal / time limit | Total time |
|---|---|---|---|---|---|
| piecewise-quadratic relaxation | `tanh.pq` | `extended/*/tanh/pq.csv` | 2026-12-05 20:25 to 2026-12-07 04:51 | 8 / 20 | 236.22 h |

- **Settings:** `configs/benchmark_tanh_10h.yaml` (as `configs/benchmark_tanh.yaml` but
  `time_limit: 36000`) on the networks in `configs/benchmark_tanh_10h_networks.txt`; same hardware
  and Python as the 3000 s run (skylake nodes of Adroit, 6 cores, 32 GB per task; the largest used
  21 GB), one Slurm array task per network:
  `sbatch --array=0-27 --time=11:00:00 --mem=32G scripts/slurm/benchmark_tanh.sbatch configs/benchmark_tanh_10h.yaml configs/benchmark_tanh_10h_networks.txt`.
- **Newly optimal (8):** Ackley h3x20; Himmelblau h2x50, h3x20, h3x30, h3x40, h4x10; Peaks h3x20,
  h4x10, in 1.4–9.8 h. With the 3000 s run, 40 of the 60 tanh networks are solved within 10 h.
- **Still at the limit (20):** Ackley h3x30–h3x50 and h4x10–h4x50 (8), Himmelblau h3x50 and
  h4x20–h4x50 (5), Peaks h3x30–h3x50 and h4x20–h4x50 (7). 12 of them found no
  solution (Ackley h4x20, h4x30, h4x40, h4x50; Himmelblau h3x50, h4x20, h4x30, h4x40, h4x50;
  Peaks h3x50, h4x30, h4x50). On the 4-layer networks the bound barely moved in the extra 9 h
  (e.g. Ackley h4x50 −1.663 → −1.663, Himmelblau h4x50 −573.6 → −571.8): for these the time limit
  is not what holds `tanh.pq` back.
- **Incumbents:** where both runs found one, the 10 h incumbent is better, often much (Himmelblau
  h3x40 91.3 → −6.1); the caveats on `objective` vs. `network_value_at_x` above still apply.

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

## Piecewise-linear tanh benchmark

The PWL runtime CSVs share the columns above with `pq.csv`. Each benchmark has
one file per encoding and segment count, named `pwl_<encoding>_<segments>.csv`,
and an exact nonlinear baseline in `pwl_exact.csv`. The `method` column identifies
the study variant (for example, `tanh.pwl_sos2_4` or `tanh.pwl_exact`). Fields missing
from the original summaries are blank. The original pilot records, including
the benchmark-function value at the solution, are in `pwl_runs/` for
[Ackley](ackley/tanh/), [Himmelblau](himmelblau/tanh/), and [Peaks](peaks/tanh/).
Each `pwl_protocol.json` beside the PWL CSVs records the study settings. JSON null marks
metadata unavailable from the saved artifacts.

The study used the saved weights and the input box in each network's metadata. Each neuron has equally spaced knots between its interval-arithmetic preactivation bounds. Knot heights are exact tanh values. Between knots the activation uses linear interpolation.

### Accuracy on 60 networks

For each trained tanh network, `pwl_runs/accuracy.csv` compares its PWL prediction with its original tanh prediction on the first 64 raw input rows of the corresponding saved dataset. These are deterministic sample errors in raw output units, not worst-case bounds or held-out test metrics. Across the 60 networks, the median of the per-network mean absolute errors was 1.8930 with four segments, 0.8240 with eight and 0.3143 with sixteen. The benchmark functions have different output scales.

### Optimization on three networks

The encoding and segment CSVs contain 18 Gurobi solves: one saved single-hidden-layer, ten-neuron network per function, three segment counts and two encodings. pwl_exact.csv reports three nonlinear Gurobi solves on the same boxes, using tanh(z) = 2 logistic(2z) − 1. All 21 solves reached solver status 2 (optimal within tolerance). The time limit was 3000 seconds and the thread limit was two. Each runtime is one observation on a shared machine.

| Pieces per neuron | Median DCC seconds | Median SOS2 seconds |
|---|---:|---:|
| 4 | 0.131 | 0.063 |
| 8 | 0.202 | 0.121 |
| 16 | 0.545 | 0.145 |

Compare `network_value_at_x` in the PWL runtime CSVs with `objective` in `pwl_exact.csv` to assess the input chosen by PWL. For Peaks, the original NN evaluated at the SOS2 solution improved from −5.50942 (four pieces) to −6.04851 (eight or sixteen). Exact nonlinear optimization found −6.05197. The PWL solver bound applies only to the approximated network.

### Fixed-input correctness

The two-layer, ten-neuron-per-layer Peaks network was fixed at (0.37, −1.21). Both encodings matched an independently evaluated piecewise-linear forward pass within 0.000007 for each of the three segment counts. See [the fixed-input CSV](peaks/tanh/pwl_runs/fixed/fixed_inputs.csv). These runs exercised native Gurobi. The separate tests/test_pwl_network.py targets the registered Pyomo method.

### Method and error guarantee

On a segment [a,b], let t = (z−a)/(b−a). The activation is constrained to
(1−t)tanh(a) + t tanh(b). DCC uses binary segment selection. SOS2 allows at most
two neighboring knot weights to be nonzero. Both enforce the same interpolant.

The interpolation remainder gives absolute error at most
max|tanh″| (b−a)²/8. Since tanh″(z) = −2 tanh(z)(1−tanh²(z)), its largest
absolute value is 4/(3√3). The resulting single-neuron bound is
(b−a)²/(6√3). Doubling the uniform segment count divides this bound by four.
It applies to one activation at a fixed input. Errors can propagate through
the network weights. The chord lies above tanh on negative intervals and
below it on positive intervals, so the PWL optimization bound does not
certify the exact network minimum.

### Tests for the package implementation

The grid tests cover invalid counts, nested refinement, endpoint preservation,
curvature direction, and the interpolation error estimate on seeded random
intervals. The network integration test fixes two inputs in turn on a saved
two-layer network and minimizes and maximizes its output. It compares both
objectives with independent NumPy interpolation, for 4, 8 and 16 pieces.
DCC has HiGHS and Gurobi cases, and SOS2 uses Gurobi; CI runs all of them.

The runtime CSVs record no git commit, but they reproduce with the package: rebuilding each
of the 18 models with `embed(net, "tanh.pwl", representation=..., segments=...)` and solving
it with `gurobi_direct` (2 threads, Gurobi 13.0.3) gives the same minimizer and the same
objective within 5e-4, and recomputing `pwl_runs/accuracy.csv` gives the same errors within 1e-12.
