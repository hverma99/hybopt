# Installation

hybopt needs Python 3.11 or newer.

```console
pip install hybopt            # with HiGHS, an open-source MILP solver
pip install "hybopt[gurobi]"  # also gurobipy
```

PyTorch is a dependency. On Linux, pip installs its CUDA build by default, which adds gigabytes that
hybopt does not use. For the CPU build, install torch from the PyTorch CPU index first:

```console
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install hybopt
```

## Solvers

hybopt builds Pyomo models, so any solver Pyomo can reach works. These are the ones it is tested with:

| Pyomo name | Solves | Comes with |
|---|---|---|
| `appsi_highs` | the MILPs of the ReLU methods (the default of `minimize_output`) | `pip install hybopt` |
| `gurobi_direct` | the MILPs of the ReLU methods, and the convex MIQCPs of `tanh.pq` | `hybopt[gurobi]` |
| `gurobi_persistent` | the LPs of the bound tightening in `relu.bigm_obbt` (else HiGHS) | `hybopt[gurobi]` |

Choose the solver with `minimize_output(net, method, solver="gurobi_direct")`.

## Gurobi licenses

The `gurobipy` package includes a size-limited license: at most 2000 variables and 2000 linear
constraints, or 200 variables when the model has quadratic terms. Larger models need a full license,
which is free for academic use ([Gurobi for academia](https://www.gurobi.com/academia/)). Gurobi
looks for the license file `gurobi.lic` in your home folder, or where `GRB_LICENSE_FILE` points.

## Development

To work on hybopt itself, see [Contributing](contributing.md).
