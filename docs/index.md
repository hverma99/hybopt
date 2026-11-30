# hybopt

Embed trained ReLU and tanh feed-forward networks in Pyomo optimization models, with the
formulation chosen by name, and benchmark the formulations against each other.

hybopt takes a dense network with box-bounded inputs, built from weight arrays, a PyTorch model or
a surrogate trained with `hybopt.ann`. It writes the network into a Pyomo model with a method from
its registry, and solves the model with HiGHS or Gurobi.

```{toctree}
:maxdepth: 2

installation
quickstart
methods
contributing
changelog
api
```
