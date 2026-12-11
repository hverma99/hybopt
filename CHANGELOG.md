# Changelog

All notable changes to hybopt are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

### Added

- Documentation pages: installation (solvers and Gurobi licenses), a quickstart whose examples run
  as tests, the methods, a contributing guide and the changelog.
- `relu.bigm_scaled_obbt`: big-M with LP-based bound tightening on the a-posteriori scaled network.
- `scripts/benchmark.py`: a resumable runtime study of the ReLU methods with Gurobi (one row per
  network, method and seed; finished runs are kept across interruptions), and its results for
  `relu.bigm_ia`, `relu.bigm_obbt`, `relu.bigm_scaled` and `relu.bigm_scaled_obbt` on all 60 trained
  ReLU networks, in `results/<benchmark>/<activation>/<method>.csv` (one CSV per method; the
  columns are explained in `results/README.md`).
- Results of `tanh.pq` on all 60 trained tanh networks with the same protocol, in
  `results/<benchmark>/tanh/pq.csv`, run on the Adroit cluster with
  `configs/benchmark_tanh.yaml` and `scripts/slurm/benchmark_tanh.sbatch` (one Slurm array task per
  network).
- The 28 tanh networks that hit 3000 s, solved again with a 10 h limit
  (`configs/benchmark_tanh_10h.yaml`), in `results/extended/<benchmark>/tanh/pq.csv`;
  `scripts/slurm/benchmark_tanh.sbatch` takes an optional config and list of networks.
- `tanh.pwl`: a piecewise-linear approximation of tanh with uniform knots over each neuron's
  interval bounds, encoded with binaries (`representation="DCC"`) or SOS2 constraints
  (`"SOS2"`), with `segments` pieces per neuron (default 8).
- Results of `tanh.pwl` (both encodings; 4, 8 and 16 segments) on one single-layer tanh network
  per benchmark, beside a nonlinear Gurobi baseline, and its approximation error on all 60 tanh
  networks, in `results/<benchmark>/tanh/pwl_*.csv` and `pwl_runs/` (moved from
  `outputs/pwl_testing/`).

### Changed

- `tanh.pq` warns when `max_pieces` stops the bisection before `tol` is met, which the defaults do
  on most trained networks, and records the widest band in `block.max_band_width`.
- The API reference shows the full docstring of every function and class (parameters, returns,
  attributes, and the variables and constraints a method adds), not only its first line. The
  docstrings follow the NumPy format.

### Fixed

- `Dataset.from_csv`, `load_samples` and `ANNSurrogate.load` no longer pass pandas'
  `float_precision`, deprecated in pandas 3; float columns are still read back exactly.

## [0.1.0] - 2026-11-30

The first release. It needs Python 3.11 or newer; Gurobi support is the optional extra
`hybopt[gurobi]`, and HiGHS comes with every install.

### Added

- `hybopt.data`: `Dataset` (checked arrays, column names, input box) and seeded train/validation/test splits.
- `hybopt.ann`: ANN surrogates (`fit_ann`, `ANNSurrogate`) with ReLU or tanh activations, trained with
  PyTorch and saved as `model.pt` + `meta.json`.
- `hybopt.benchmarks`: the Peaks, Ackley and Himmelblau test functions with their domains and known
  minima, sampling, and CSV files of the samples.
- `hybopt.net.FeedForwardNet`, built from arrays, a PyTorch model or a saved surrogate.
- `hybopt.bounds`: pre-activation bounds by interval arithmetic (`interval_bounds`) and, for
  ReLU networks, by LP-based bound tightening (`obbt_bounds`, with Gurobi if installed, else
  HiGHS).
- `hybopt.methods`: the method registry, with `relu.bigm_ia` (big-M with interval bounds),
  `relu.bigm_obbt` (big-M with LP-based bound tightening), `relu.bigm_scaled` (big-M on the
  a-posteriori scaled network) and `tanh.pq` (piecewise-quadratic relaxation of tanh).
- `hybopt.embed.embed` and `hybopt.solve.minimize_output`.
- Scripts to generate the benchmark data and train the benchmark networks, and the trained networks
  in `outputs/`.

[Unreleased]: https://github.com/hverma99/hybopt/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/hverma99/hybopt/releases/tag/v0.1.0
