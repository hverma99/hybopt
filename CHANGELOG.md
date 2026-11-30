# Changelog

All notable changes to hybopt are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

The first release, 0.1.0.

### Added

- `hybopt.data`: `Dataset` (checked arrays, column names, input box) and seeded train/validation/test splits.
- `hybopt.ann`: ANN surrogates (`fit_ann`, `ANNSurrogate`) with ReLU or tanh activations, trained with
  PyTorch and saved as `model.pt` + `meta.json`.
- `hybopt.benchmarks`: the Peaks, Ackley and Himmelblau test functions with their domains and known
  minima, sampling, and CSV files of the samples.
- `hybopt.net.FeedForwardNet`, built from arrays, a PyTorch model or a saved surrogate.
- `hybopt.bounds.interval_bounds`: pre-activation bounds by interval arithmetic.
- `hybopt.methods`: the method registry, with `relu.bigm_ia` (big-M with interval bounds) and
  `tanh.pq` (piecewise-quadratic relaxation of tanh).
- `hybopt.embed.embed` and `hybopt.solve.minimize_output`.
- Scripts to generate the benchmark data and train the benchmark networks, and the trained networks
  in `outputs/`.

### Changed

- The benchmark problems moved from the top-level package `benchmarks` to `hybopt.benchmarks`.
- `gurobipy` is now the optional extra `hybopt[gurobi]`.
- Python 3.11 or newer is required.
- The version comes from git tags (hatchling with hatch-vcs).
