# hybopt

[![PyPI](https://img.shields.io/pypi/v/hybopt)](https://pypi.org/project/hybopt/)
[![Python](https://img.shields.io/pypi/pyversions/hybopt)](https://pypi.org/project/hybopt/)
[![CI](https://github.com/hverma99/hybopt/actions/workflows/ci.yml/badge.svg)](https://github.com/hverma99/hybopt/actions/workflows/ci.yml)
[![Docs](https://github.com/hverma99/hybopt/actions/workflows/docs.yml/badge.svg)](https://hverma99.github.io/hybopt/)

Embed trained ReLU and tanh feed-forward neural networks in Pyomo optimization models, and benchmark
the formulations that do it.

hybopt takes a dense network with box-bounded inputs, writes it into a Pyomo model with a method chosen
by name (for example `"relu.bigm_ia"`, big-M with interval-arithmetic bounds, or `"tanh.pq"`, a
piecewise-quadratic relaxation of tanh), and solves it with HiGHS or Gurobi.

## Installation

```console
pip install hybopt            # HiGHS (open source) included
pip install "hybopt[gurobi]"  # adds gurobipy
```

The `gurobipy` wheel ships a size-limited license. Larger models need your own Gurobi license.

## Quickstart

```python
from hybopt.net import FeedForwardNet
from hybopt.solve import minimize_output

# y = 2 relu(x - 1) - relu(x) on the input box [-2, 3]
net = FeedForwardNet([[[1.0], [1.0]], [[2.0, -1.0]]], [[-1.0, 0.0], [0.0]], "relu", [-2.0], [3.0])
solution = minimize_output(net, "relu.bigm_ia")
print(solution.x, solution.objective)  # minimum -1 at x = 1
```

Networks trained with `hybopt.ann` load with `FeedForwardNet.load(folder)`; PyTorch models convert with
`FeedForwardNet.from_torch(model, lower_bound, upper_bound)`. Use `hybopt.embed.embed` to add a network
to a larger Pyomo model.

## Documentation

https://hverma99.github.io/hybopt/: [installation](https://hverma99.github.io/hybopt/installation.html),
[quickstart](https://hverma99.github.io/hybopt/quickstart.html),
[methods](https://hverma99.github.io/hybopt/methods.html) and the
[API reference](https://hverma99.github.io/hybopt/api.html). To work on hybopt, see
[CONTRIBUTING.md](https://github.com/hverma99/hybopt/blob/main/CONTRIBUTING.md).
