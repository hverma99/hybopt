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
  ReLU networks in `outputs/relu/benchmark/gurobi_t3000_th6/`.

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
